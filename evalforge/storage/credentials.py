import json
import os
from pathlib import Path
from threading import RLock


class CredentialStoreError(RuntimeError):
    pass


class CredentialStore:
    def __init__(self, base_dir: Path) -> None:
        self.directory = base_dir / ".evalforge-secrets"
        self.file = self.directory / "credentials.json"
        self.lock = RLock()

    def _cipher(self):
        key = os.getenv("EVALFORGE_CREDENTIALS_KEY", "").strip()
        if not key:
            raise CredentialStoreError(
                "EVALFORGE_CREDENTIALS_KEY is missing. Set a Fernet key in the server environment before saving credentials."
            )
        try:
            from cryptography.fernet import Fernet, InvalidToken
            return Fernet(key.encode("ascii"))
        except (ImportError, ValueError) as exc:
            raise CredentialStoreError(
                "EVALFORGE_CREDENTIALS_KEY is invalid. Generate a Fernet key and configure it on the server."
            ) from exc

    def load(self) -> dict:
        with self.lock:
            if not self.file.exists():
                return {}
            cipher = self._cipher()
            try:
                payload = cipher.decrypt(self.file.read_bytes())
                value = json.loads(payload.decode("utf-8"))
                return value if isinstance(value, dict) else {}
            except Exception as exc:
                raise CredentialStoreError("The encrypted credential store could not be read. Verify EVALFORGE_CREDENTIALS_KEY.") from exc

    def save(self, values: dict) -> None:
        with self.lock:
            cipher = self._cipher()
            self.directory.mkdir(parents=True, exist_ok=True)
            encrypted = cipher.encrypt(json.dumps(values, ensure_ascii=False).encode("utf-8"))
            temporary = self.file.with_suffix(".tmp")
            temporary.write_bytes(encrypted)
            os.replace(temporary, self.file)

    def update(self, changes: dict, removals: list[str] | None = None) -> dict:
        values = self.load()
        for name in removals or []:
            values.pop(name, None)
        values.update(changes)
        self.save(values)
        return values

    def remove(self, names: list[str]) -> dict:
        return self.update({}, names)
