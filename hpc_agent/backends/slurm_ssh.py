"""SSH + Slurm backend for external HPC (Fugaku-class clusters included via config).

Requires OpenSSH client (`ssh`, `scp`) on PATH. Never embeds credentials.
Dry-run mode writes a local sbatch script and returns DRY_RUN without connecting.
"""
from __future__ import annotations

import json
import re
import shlex
import subprocess
import time
from pathlib import Path

from hpc_agent.backends.base import Backend, JobHandle, JobResult, JobSpec, JobState
from hpc_agent.config import SSHConfig


SBATCH_RE = re.compile(r"Submitted batch job\s+(\d+)", re.I)


class SlurmSSHBackend(Backend):
    def __init__(self, ssh: SSHConfig, dry_run: bool = False, local_staging: str = ".photon/hpc_slurm_staging"):
        self.ssh = ssh
        self.dry_run = dry_run
        self.staging = Path(local_staging)
        self.staging.mkdir(parents=True, exist_ok=True)
        self._local: dict[str, JobHandle] = {}

    def _ssh_base(self) -> list[str]:
        if not self.ssh.host or not self.ssh.user:
            raise RuntimeError("ssh.host and ssh.user are required for slurm_ssh")
        cmd = ["ssh", "-p", str(self.ssh.port), "-o", "BatchMode=yes"]
        if self.ssh.identity_file:
            cmd.extend(["-i", self.ssh.identity_file])
        cmd.append(f"{self.ssh.user}@{self.ssh.host}")
        return cmd

    def _run_ssh(self, remote_command: str, check: bool = True) -> subprocess.CompletedProcess:
        cmd = self._ssh_base() + [remote_command]
        return subprocess.run(cmd, capture_output=True, text=True, check=check)

    def render_sbatch(self, spec: JobSpec) -> str:
        lines = [
            "#!/bin/bash",
            f"#SBATCH -J {spec.name.replace(' ', '_')}",
            f"#SBATCH -N {max(1, spec.nodes)}",
            f"#SBATCH -t {max(1, spec.walltime_minutes)}",
            "#SBATCH -o %x-%j.out",
            "#SBATCH -e %x-%j.err",
        ]
        if self.ssh.partition:
            lines.append(f"#SBATCH -p {self.ssh.partition}")
        if self.ssh.account:
            lines.append(f"#SBATCH -A {self.ssh.account}")
        for extra in self.ssh.extra_sbatch:
            lines.append(f"#SBATCH {extra}")
        lines.append("set -euo pipefail")
        if self.ssh.module_load:
            lines.append(self.ssh.module_load)
        lines.append(f"mkdir -p {shlex.quote(spec.output_dir or '.')}")
        lines.append(f"cd {shlex.quote(spec.output_dir or '.')}")
        # Persist parameters for the external solver wrapper.
        params_json = json.dumps(spec.parameters)
        lines.append(f"cat > params.json <<'EOF'\n{params_json}\nEOF")
        if spec.script_body.strip():
            lines.append(spec.script_body.strip())
        elif spec.command.strip():
            lines.append(spec.command.strip())
        else:
            # Generic hook: cluster-side wrapper reads params.json
            lines.append("# external numerical code — replace with site wrapper")
            lines.append("echo '{\"residual\": null}' > metrics.json")
            lines.append("echo 'ERROR: no command/script_body set' >&2")
            lines.append("exit 2")
        return "\n".join(lines) + "\n"

    def submit(self, spec: JobSpec) -> JobHandle:
        script = self.render_sbatch(spec)
        local = self.staging / f"{spec.name}-{int(time.time())}.sbatch"
        local.write_text(script, encoding="utf-8")
        if self.dry_run:
            handle = JobHandle(
                job_id=f"dry-{local.stem}",
                spec=spec,
                state=JobState.DRY_RUN,
                remote_path=str(local),
            )
            self._local[handle.job_id] = handle
            return handle

        remote_dir = self.ssh.remote_workdir.rstrip("/") + f"/{spec.name}"
        self._run_ssh(f"mkdir -p {shlex.quote(remote_dir)}")
        scp = ["scp", "-P", str(self.ssh.port)]
        if self.ssh.identity_file:
            scp.extend(["-i", self.ssh.identity_file])
        remote_script = f"{remote_dir}/job.sbatch"
        scp.extend([str(local), f"{self.ssh.user}@{self.ssh.host}:{remote_script}"])
        subprocess.run(scp, capture_output=True, text=True, check=True)
        result = self._run_ssh(f"cd {shlex.quote(remote_dir)} && sbatch job.sbatch")
        match = SBATCH_RE.search(result.stdout)
        if not match:
            raise RuntimeError(f"sbatch failed: stdout={result.stdout!r} stderr={result.stderr!r}")
        handle = JobHandle(
            job_id=match.group(1),
            spec=spec,
            state=JobState.PENDING,
            remote_path=remote_dir,
        )
        self._local[handle.job_id] = handle
        return handle

    def poll(self, handle: JobHandle) -> JobHandle:
        if handle.state == JobState.DRY_RUN:
            return handle
        result = self._run_ssh(
            f"squeue -j {shlex.quote(handle.job_id)} -h -o '%T' || true",
            check=False,
        )
        state_token = (result.stdout or "").strip().splitlines()
        if not state_token:
            # Not in queue — assume finished; sacct for detail optional.
            handle.state = JobState.COMPLETED
            return handle
        token = state_token[0].upper()
        if token in {"PD", "PENDING"}:
            handle.state = JobState.PENDING
        elif token in {"R", "RUNNING", "CG", "CONFIGURING"}:
            handle.state = JobState.RUNNING
        elif token in {"F", "FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL"}:
            handle.state = JobState.FAILED
        elif token in {"CA", "CANCELLED"}:
            handle.state = JobState.CANCELLED
        else:
            handle.state = JobState.COMPLETED
        return handle

    def collect(self, handle: JobHandle) -> JobResult:
        if handle.state == JobState.DRY_RUN:
            return JobResult(
                handle=handle,
                state=JobState.DRY_RUN,
                metrics={},
                stdout=Path(handle.remote_path).read_text(encoding="utf-8"),
                artifacts={"sbatch": handle.remote_path},
            )
        metrics: dict[str, float] = {}
        stdout = ""
        stderr = ""
        # Best-effort pull metrics.json from remote workdir.
        try:
            pull = self._run_ssh(
                f"cat {shlex.quote(handle.remote_path + '/metrics.json')} 2>/dev/null || true",
                check=False,
            )
            stdout = pull.stdout
            if pull.stdout.strip():
                raw = json.loads(pull.stdout)
                metrics = {k: float(v) for k, v in raw.items() if isinstance(v, (int, float))}
        except (json.JSONDecodeError, ValueError):
            stderr = "failed to parse metrics.json"
        state = handle.state if handle.state not in {JobState.PENDING, JobState.RUNNING} else JobState.COMPLETED
        return JobResult(handle=handle, state=state, metrics=metrics, stdout=stdout, stderr=stderr)

    def cancel(self, handle: JobHandle) -> JobHandle:
        if handle.state == JobState.DRY_RUN:
            handle.state = JobState.CANCELLED
            return handle
        self._run_ssh(f"scancel {shlex.quote(handle.job_id)}", check=False)
        handle.state = JobState.CANCELLED
        return handle
