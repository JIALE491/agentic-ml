from pathlib import Path

import pytest

from agentic_ml.harness import host

VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                     3663.
Pages active:                                  74243.
Pages inactive:                                72938.
Pages speculative:                               648.
Pages wired down:                             117098.
Pages purgeable:                                  64.
"Translation faults":                   855667495671.
Anonymous pages:                               96441.
Pages occupied by compressor:                 218749.
Swapouts:                                  164949031.
"""


def test_vm_stat_is_read_in_megabytes() -> None:
    memory = host.parse_vm_stat(VM_STAT)
    assert memory.free_mb == round((3663 + 648) * 16384 / 2**20, 1)
    assert memory.swapouts == 164949031


MEMINFO = """MemTotal:        8000000 kB
MemFree:          500000 kB
MemAvailable:    3072000 kB
Unevictable:       10240 kB
Mlocked:               0 kB
SwapTotal:       2097152 kB
SwapFree:        1048576 kB
"""
VMSTAT = """pgpgin 100
pswpin 7
pswpout 42
"""


def test_linux_memory_is_read_in_the_same_terms() -> None:
    memory = host.parse_meminfo(MEMINFO, VMSTAT)
    assert memory.free_mb == 3000.0
    assert memory.swapouts == 42
    assert memory.swap_used_mb == 1024.0


def test_macos_swap_in_use_is_read_from_sysctl() -> None:
    text = "vm.swapusage: total = 8192.00M  used = 6867.19M  free = 1324.81M  (encrypted)"
    assert host.parse_swapusage(text) == 6867.2
    assert host.parse_swapusage("vm.swapusage: total = 2.00G  used = 1.50G  free = 0.50G") == 1536.0
    assert host.parse_swapusage("nothing") is None


def test_the_load_says_free_memory_and_swap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(host, "memory", lambda: host.parse_meminfo(MEMINFO, VMSTAT))
    assert host.load() == "free memory 3000 MB, swap in use 1024 MB"
    monkeypatch.setattr(host, "memory", lambda: None)
    assert host.load() == "free memory unknown"


def test_no_code_looks_at_which_apps_are_open() -> None:
    """No search of the process list, and no app named, in the package or scripts."""
    root = Path(__file__).resolve().parents[1]
    files = [*(root / "src").rglob("*.py"), *(root / "scripts").glob("*")]
    for path in files:
        if not path.is_file():
            continue
        text = path.read_text().lower()
        for needle in ("chrome", "visual studio", "vscode", '"ps", "-ao'):
            assert needle not in text, f"{path.relative_to(root)} names {needle!r}"
    assert host.open_apps() is None
