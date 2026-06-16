from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from src.config import PROMPTS_DIR


@dataclass
class PromptVersion:
    name: str
    version: str
    system: str
    template: str
    created_at: str
    checksum: str
    metadata: dict | None = None


DEFAULT_SYSTEM = (
    "You are a precise enterprise assistant. Answer ONLY using the provided context. "
    "If the context is insufficient, say you don't know. Always cite sources as [source:page]."
)

DEFAULT_TEMPLATE = """Context:
{context}

Question: {question}

Answer with citations:"""


class PromptRegistry:
    def __init__(self, registry_path: Path | None = None):
        self.registry_path = registry_path or (PROMPTS_DIR / "registry.json")
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self._versions: dict[str, list[PromptVersion]] = {}
        self._load()

    def _load(self) -> None:
        if self.registry_path.exists():
            data = json.loads(self.registry_path.read_text(encoding="utf-8"))
            for name, versions in data.items():
                self._versions[name] = [PromptVersion(**v) for v in versions]
        else:
            self.register(
                "default",
                DEFAULT_SYSTEM,
                DEFAULT_TEMPLATE,
                version="1.0.0",
                metadata={"description": "Baseline RAG prompt"},
            )

    def _save(self) -> None:
        payload = {
            name: [asdict(v) for v in versions]
            for name, versions in self._versions.items()
        }
        self.registry_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @staticmethod
    def _checksum(system: str, template: str) -> str:
        content = f"{system}||{template}"
        return hashlib.sha256(content.encode()).hexdigest()[:12]

    def register(
        self,
        name: str,
        system: str,
        template: str,
        version: str | None = None,
        metadata: dict | None = None,
    ) -> PromptVersion:
        checksum = self._checksum(system, template)
        existing = self._versions.get(name, [])
        if any(v.checksum == checksum for v in existing):
            return existing[-1]

        if version is None:
            version = f"1.0.{len(existing)}"

        pv = PromptVersion(
            name=name,
            version=version,
            system=system,
            template=template,
            created_at=datetime.now(timezone.utc).isoformat(),
            checksum=checksum,
            metadata=metadata,
        )
        self._versions.setdefault(name, []).append(pv)
        self._save()
        return pv

    def get(self, name: str = "default", version: str | None = None) -> PromptVersion:
        versions = self._versions.get(name)
        if not versions:
            raise KeyError(f"Prompt not found: {name}")
        if version:
            for v in versions:
                if v.version == version:
                    return v
            raise KeyError(f"Version {version} not found for prompt {name}")
        return versions[-1]

    def list_versions(self, name: str = "default") -> list[PromptVersion]:
        return list(self._versions.get(name, []))

    def render(self, name: str, question: str, context: str, version: str | None = None) -> tuple[str, str]:
        pv = self.get(name, version)
        user_prompt = pv.template.format(context=context, question=question)
        return pv.system, user_prompt
