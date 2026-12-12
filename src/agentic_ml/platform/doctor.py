"""`agentic-ml doctor`: is this machine ready to run the project?

Each check says what it found and, when something is missing, the one command that fixes it.
It reads and asks; it changes nothing, downloads nothing and starts no run.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from agentic_ml.agents import ollama, systems
from agentic_ml.data import registry, split
from agentic_ml.paths import data_root
from agentic_ml.platform import profiles, providers, trial
from agentic_ml.sandbox import docker


@dataclass(frozen=True)
class Found:
    check: str
    ok: bool
    said: str
    fix: str | None = None  # the command that fixes it, when it isn't ok

    def line(self) -> str:
        mark = "ok" if self.ok else "!!"
        return f"{mark}  {self.check}: {self.said}" + (f"\n    fix: {self.fix}" if self.fix else "")


def _docker() -> Found:
    if shutil.which("docker") is None:
        return Found("Docker", False, "no docker command", "install Docker and start it")
    try:
        done = subprocess.run(
            ["docker", "version", "--format", "{{.Server.Version}}"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return Found("Docker", False, "the daemon doesn't answer", "start Docker")
    if done.returncode != 0:
        return Found("Docker", False, "the daemon doesn't answer", "start Docker")
    return Found("Docker", True, f"server {done.stdout.strip()}")


def _image() -> Found:
    try:
        docker.check_image()
    except docker.ImageNotFound:
        return Found(
            "sandbox image",
            False,
            f"Docker can't find {docker.IMAGE}",
            "uv run agentic-ml build-sandbox",
        )
    except docker.StaleImage:
        return Found(
            "sandbox image",
            False,
            f"{docker.IMAGE} was built from different code than this checkout",
            "uv run agentic-ml build-sandbox, which rebuilds it from this checkout",
        )
    except docker.DockerUnreachable:
        return Found("sandbox image", False, "Docker doesn't answer", "start Docker")
    return Found("sandbox image", True, f"{docker.IMAGE}, built from this code")


def _ollama() -> Found:
    try:
        return Found("Ollama", True, f"version {ollama.version()} at {ollama.HOST}")
    except OSError:
        return Found(
            "Ollama",
            False,
            f"nothing answers at {ollama.HOST}",
            "install Ollama and start it: https://ollama.com",
        )


def _published_model() -> Found:
    record = systems.model_record()
    try:
        ollama.check_served(record.name, str(record.ollama_version), str(record.model_digest))
    except ollama.ModelChanged as changed:
        return Found(
            "the published model",
            False,
            f"{changed}. New runs of the published systems need exactly it; replays and "
            "trials don't",
            f"ollama pull {record.name}, on Ollama "
            f"{record.ollama_version}; or run a trial with your own model "
            "(docs/other-models.md)",
        )
    except OSError:
        return Found("the published model", False, "Ollama doesn't answer", "start Ollama")
    return Found("the published model", True, f"{record.name}, as v1's record names it")


def _memory() -> Found:
    try:
        mode = systems.memory_mode()
    except systems.NoMemoryMode:
        return Found("memory decision", False, "none recorded", "uv run agentic-ml memory-mode")
    said = {"page": "kept loaded, and paged,", "unload": "unloaded"}.get(mode, mode)
    return Found("memory decision", True, f"the model is {said} while the tools train")


def _splits(root: Path | None = None) -> Found:
    root = root or data_root()
    manifest = split.load_manifest()
    drawn = [d["did"] for d in registry.load_datasets()]
    missing = [did for did in drawn if split.missing(manifest[did], root)]
    if missing:
        return Found(
            "sealed splits",
            False,
            f"{len(missing)} of {len(drawn)} datasets missing",
            "uv run agentic-ml split, which downloads them from OpenML and checks each file",
        )
    return Found("sealed splits", True, f"all {len(drawn)} datasets restored")


def _trials() -> list[Found]:
    found = []
    for path in sorted(trial.TRIALS.glob("*/model.json")):
        name = path.parent.name
        record = systems.model_record(path)
        server = json.loads(path.read_text()).get("server")
        try:
            if server:
                providers.check_listed(record.name, server)
            else:
                ollama.check_served(
                    record.name, str(record.ollama_version), str(record.model_digest)
                )
            found.append(Found(f"trial {name}", True, f"{record.name}, as its record names it"))
        except ollama.ModelChanged as changed:
            found.append(
                Found(
                    f"trial {name}",
                    False,
                    str(changed),
                    "a trial is pinned to its model: start a new one with trial-init",
                )
            )
        except (OSError, providers.ProviderError):
            found.append(
                Found(
                    f"trial {name}",
                    False,
                    f"{server or 'Ollama'} doesn't answer",
                    "start its server" if server else "start Ollama",
                )
            )
    return found


def _profile(name: str) -> Found:
    """A profile's model, still served as the profile recorded it."""
    try:
        record = profiles.get(name)
        profiles.check(name)
    except profiles.ProfileError as refused:
        fix = (f"uv run agentic-ml model-add {name} --model TAG" if "no profile" in str(refused)
               else f"start its server, pull the model, or record it again with model-add "
               f"{name} ... --replace")  # fmt: skip
        return Found(f"profile {name}", False, str(refused), fix)
    except (OSError, providers.ProviderError) as error:
        return Found(f"profile {name}", False, f"its server doesn't answer: {error}",
                     "start its server")  # fmt: skip
    return Found(f"profile {name}", True, profiles.described(record))


CHECKS: tuple[Callable[[], Found], ...] = (
    _docker,
    _image,
    _ollama,
    _published_model,
    _memory,
    _splits,
)


def checks(profile: str | None = None) -> list[Found]:
    """Every check, in order; one that fails doesn't stop the rest. With `profile`, that
    profile's model too."""
    found = []
    for check in CHECKS:
        try:
            found.append(check())
        except Exception as error:  # a check that can't run says so, as its own finding
            found.append(Found(check.__name__.strip("_"), False, f"couldn't check: {error!r}"))
    return found + _trials() + ([_profile(profile)] if profile else [])


def run(profile: str | None = None) -> int:
    found = checks(profile)
    for item in found:
        print(item.line())
    bad = [f for f in found if not f.ok]
    if bad:
        print(f"\n{len(bad)} of {len(found)} checks need something; each says how.")
        return 1
    print(f"\nall {len(found)} checks pass")
    return 0
