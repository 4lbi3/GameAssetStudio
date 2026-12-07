"""Independent, host-wide memory samples for the laptop workflow verifier."""

from __future__ import annotations

import csv
import ctypes
from ctypes import wintypes
import re
import subprocess
import sys
from threading import Event, Thread


NVIDIA_SOURCE = "nvidia-smi (NVML): memory.used"
WINDOWS_SOURCE = r"Windows PDH: \GPU Adapter Memory(*)\Shared Usage"

_PDH_MORE_DATA = 0x800007D2
_PDH_FMT_LARGE = 0x00000400
_PDH_FMT_NOSCALE = 0x00001000
_PDH_VALID_VALUES = {0, 1}
_WINDOWS_ADAPTER_INSTANCE = re.compile(r"luid_0x[0-9a-f]+_0x[0-9a-f]+_phys_\d+", re.IGNORECASE)


class _PdhValue(ctypes.Structure):
    # PDH_FMT_COUNTERVALUE uses a union. PDH_FMT_LARGE selects its 64-bit member.
    _fields_ = [("status", wintypes.DWORD), ("large_value", ctypes.c_longlong)]


class _PdhItem(ctypes.Structure):
    _fields_ = [("name", wintypes.LPWSTR), ("value", _PdhValue)]


def _mib_to_bytes(value: str) -> int | None:
    value = value.strip()
    return int(value) * 1024**2 if value.isascii() and value.isdecimal() else None


def nvidia_device_memory() -> dict:
    """Return device-wide framebuffer usage keyed by NVIDIA GPU UUID."""
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=uuid,name,memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
        timeout=3,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    readings = {}
    for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
        if len(row) != 4 or not row[0].startswith("GPU-"):
            continue
        gpu_uuid, name, used_mib, total_mib = row
        readings[gpu_uuid] = {"name": name, "used_bytes": _mib_to_bytes(used_mib),
                              "total_bytes": _mib_to_bytes(total_mib)}
    return readings


def _check_pdh(status: int, operation: str, expected: int = 0) -> None:
    status &= 0xFFFFFFFF  # PDH_STATUS is signed in the Win32 API.
    if status != expected:
        raise OSError(f"{operation} returned PDH status 0x{status:08X}")


def windows_shared_gpu_memory() -> dict:
    """Read Windows WDDM shared usage in bytes, keyed by adapter LUID and physical index."""
    if sys.platform != "win32":
        raise OSError("Windows GPU performance counters are available only on Windows.")

    pdh = ctypes.WinDLL("pdh.dll")
    query = wintypes.HANDLE()
    counter = wintypes.HANDLE()
    size = wintypes.DWORD()
    count = wintypes.DWORD()
    _check_pdh(pdh.PdhOpenQueryW(None, ctypes.c_size_t(0), ctypes.byref(query)), "PdhOpenQueryW")
    try:
        _check_pdh(pdh.PdhAddEnglishCounterW(query, r"\GPU Adapter Memory(*)\Shared Usage",
                                             ctypes.c_size_t(0), ctypes.byref(counter)),
                   "PdhAddEnglishCounterW")
        _check_pdh(pdh.PdhCollectQueryData(query), "PdhCollectQueryData")
        data_format = _PDH_FMT_LARGE | _PDH_FMT_NOSCALE
        _check_pdh(pdh.PdhGetFormattedCounterArrayW(counter, data_format, ctypes.byref(size),
                                                   ctypes.byref(count), None),
                   "PdhGetFormattedCounterArrayW (size)", _PDH_MORE_DATA)
        buffer = ctypes.create_string_buffer(size.value)
        _check_pdh(pdh.PdhGetFormattedCounterArrayW(counter, data_format, ctypes.byref(size),
                                                   ctypes.byref(count), buffer),
                   "PdhGetFormattedCounterArrayW (values)")
        items = ctypes.cast(buffer, ctypes.POINTER(_PdhItem))
        readings = {}
        for item in items[:count.value]:
            if not _WINDOWS_ADAPTER_INSTANCE.fullmatch(item.name or ""):
                continue
            used = item.value.large_value
            valid = item.value.status in _PDH_VALID_VALUES and used >= 0
            readings[item.name.lower()] = {"used_bytes": used if valid else None}
        return readings
    finally:
        pdh.PdhCloseQuery(query)


class _MemorySource:
    def __init__(self, source, read):
        self.source = source
        self.read = read
        self.ready = Event()
        self.devices = {}
        self.successful_reads = 0
        self.failed_reads = 0
        self.last_error = None

    def collect(self, phase):
        try:
            readings = self.read()
        except (OSError, subprocess.SubprocessError) as error:
            self.failed_reads += 1
            self.last_error = str(error)
            return

        valid_read = False
        for key, reading in readings.items():
            device = self.devices.setdefault(key, {
                "baseline_bytes": None,
                "observed_peak_bytes": None,
                "final_bytes": None,
                "samples": 0,
                "periodic_samples": 0,
            })
            device.update({name: value for name, value in reading.items() if name != "used_bytes" and value is not None})
            used = reading["used_bytes"]
            if used is None:
                continue
            valid_read = True
            peak = device["observed_peak_bytes"]
            device["observed_peak_bytes"] = used if peak is None else max(peak, used)
            device["samples"] += 1
            if phase == "periodic":
                device["periodic_samples"] += 1
            else:
                device[f"{phase}_bytes"] = used

        if valid_read:
            self.successful_reads += 1
        else:
            self.failed_reads += 1
            self.last_error = "No valid measurements returned by the source."

    def observe(self, start, stop, interval):
        try:
            self.collect("baseline")
        finally:
            self.ready.set()
        start.wait()
        while not stop.wait(interval):
            self.collect("periodic")
        self.collect("final")

    def summary(self, disabled_reason):
        return {
            "source": self.source,
            "status": "available" if self.successful_reads else "unavailable",
            "successful_reads": self.successful_reads,
            "failed_reads": self.failed_reads,
            "last_error": disabled_reason or self.last_error,
            "devices": self.devices,
        }


class GPUMemorySampler:
    """Sample each sensor independently from before prompt submission to observed completion."""

    def __init__(self, interval=1.0, *, local_backend=True):
        self.interval = interval
        self.local_backend = local_backend
        self.start = Event()
        self.stop = Event()
        self.sources = {
            "nvidia_device_memory": _MemorySource(NVIDIA_SOURCE, nvidia_device_memory),
            "windows_shared_gpu_memory": _MemorySource(WINDOWS_SOURCE, windows_shared_gpu_memory),
        }
        self.threads = []

    def __enter__(self):
        if self.local_backend:
            try:
                for name, source in self.sources.items():
                    thread = Thread(target=source.observe, args=(self.start, self.stop, self.interval),
                                    name=name, daemon=True)
                    thread.start()
                    self.threads.append(thread)
                for source in self.sources.values():
                    source.ready.wait()
            except BaseException:
                self.stop.set()
                raise
            finally:
                self.start.set()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop.set()
        for thread in self.threads:
            thread.join()

    def summary(self):
        disabled_reason = None if self.local_backend else "The backend URL is not loopback. Local counters cannot establish backend GPU usage."
        return {
            "scope": "local_host" if self.local_backend else "remote_backend",
            "sampling_interval_target_seconds": self.interval if self.local_backend else None,
            "metrics_include_other_processes": True,
            **{name: source.summary(disabled_reason) for name, source in self.sources.items()},
        }
