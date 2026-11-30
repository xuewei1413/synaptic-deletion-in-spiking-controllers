"""Detached local workers and PID-creation-time identity checks."""

import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

from .full_io import PROJECT, read_json, run_lock, write_json


def process_identity(pid):
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel=ctypes.WinDLL("kernel32",use_last_error=True)
        kernel.OpenProcess.argtypes=(wintypes.DWORD,wintypes.BOOL,wintypes.DWORD)
        kernel.OpenProcess.restype=wintypes.HANDLE
        kernel.GetProcessTimes.argtypes=(wintypes.HANDLE,*([ctypes.POINTER(wintypes.FILETIME)]*4))
        kernel.GetExitCodeProcess.argtypes=(wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD))
        kernel.CloseHandle.argtypes=(wintypes.HANDLE,)
        handle=kernel.OpenProcess(0x1000,False,pid)
        if not handle:
            error=ctypes.get_last_error()
            if error in (87,1168):
                return None
            raise PermissionError(f"Cannot inspect process {pid}, Windows error {error}")
        try:
            times=[wintypes.FILETIME() for _ in range(4)]
            code=wintypes.DWORD()
            if not kernel.GetProcessTimes(handle,*(ctypes.byref(t) for t in times)):
                raise OSError("Cannot read process creation time")
            if not kernel.GetExitCodeProcess(handle,ctypes.byref(code)):
                raise OSError("Cannot read process state")
            if code.value != 259:
                return None
            token=str((times[0].dwHighDateTime << 32) | times[0].dwLowDateTime)
            return {"pid":pid,"creation_token":token}
        finally:
            kernel.CloseHandle(handle)
    try:
        raw=Path(f"/proc/{pid}/stat").read_text()
        tail=raw.rsplit(") ",1)[1].split()
        return None if tail[0] == "Z" else {"pid":pid,"creation_token":tail[19]}
    except FileNotFoundError:
        return None


def process_matches(identity):
    if not identity:
        return False
    return process_identity(identity["pid"]) == identity


def status(root):
    root=Path(root).resolve()
    value=read_json(root / "progress.json")
    campaign=read_json(root / "campaign_state.json")
    candidates=[]
    for file in sorted((root / "launches").glob("*.json"),reverse=True):
        candidates.append(read_json(file).get("process"))
    candidates.append(campaign.get("process"))
    process=None
    for identity in candidates:
        if process_matches(identity):
            process=identity
            break
    effective=value["status"]
    if effective in ("running","launching") and process is None:
        effective="interrupted"
    return {**value,"effective_status":effective,"worker_alive":process is not None,
            "live_process":process,"run_directory":str(root)}


def launch_worker(root):
    from .batch_campaign import now, verify_campaign
    root=Path(root).resolve()
    gate=root / "launch_guard"
    gate.mkdir(exist_ok=True)
    with run_lock(gate):
        verify_campaign(root)
        current=status(root)
        if current["worker_alive"]:
            raise RuntimeError("A worker for this campaign is already alive")
        if current["effective_status"] in ("completed","completed_with_prediction_deviations","development_completed"):
            raise RuntimeError("Campaign is already complete; use the separate analysis entry to reanalyze")
        with run_lock(root):
            pass
        token=now().replace(":","").replace(".","_")+"_"+uuid4().hex[:6]
        stdout=root / "logs" / (token+"_stdout.log")
        stderr=root / "logs" / (token+"_stderr.log")
        args=[sys.executable,"-B","-u","-m",
              "snn_mechanism_study.experiments.e0_m1.run_batched_campaign","worker",str(root)]
        kwargs={"cwd":PROJECT,"stdin":subprocess.DEVNULL,"close_fds":True}
        if os.name == "nt":
            startup=subprocess.STARTUPINFO()
            startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            startup.wShowWindow=0
            kwargs.update(startupinfo=startup,
                          creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP)
        else:
            kwargs["start_new_session"]=True
        with stdout.open("ab") as out, stderr.open("ab") as err:
            process=subprocess.Popen(args,stdout=out,stderr=err,**kwargs)
        identity=process_identity(process.pid)
        record={"created_at_utc":now(),"process":identity,"command":args,
                "stdout":stdout.relative_to(root).as_posix(),"stderr":stderr.relative_to(root).as_posix(),
                "detached":True,"automatic_login_task":False}
        write_json(root / "launches" / (token+".json"),record)
        return record
