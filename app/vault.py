from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from threading import RLock

from cryptography.fernet import Fernet, InvalidToken

from app.domain import ProviderName


class CredentialNotFoundError(KeyError):
    pass


@dataclass(slots=True)
class VaultItem:
    ciphertext: bytes
    expires_at: datetime


class CredentialVault:
    def __init__(self, ttl_seconds: int = 900) -> None:
        self._fernet = Fernet(Fernet.generate_key())
        self._ttl = timedelta(seconds=ttl_seconds)
        self._items: dict[tuple[str, ProviderName], VaultItem] = {}
        self._lock = RLock()

    def put(self, session_id: str, provider: ProviderName, api_key: str) -> datetime:
        expires_at = datetime.now(timezone.utc) + self._ttl
        ciphertext = self._fernet.encrypt(api_key.encode("utf-8"))
        with self._lock:
            self._items[(session_id, provider)] = VaultItem(ciphertext=ciphertext, expires_at=expires_at)
        return expires_at

    def get(self, session_id: str, provider: ProviderName) -> str:
        with self._lock:
            item = self._items.get((session_id, provider))
        if item is None or item.expires_at <= datetime.now(timezone.utc):
            self.delete(session_id, provider)
            raise CredentialNotFoundError(f"No active credential for {provider}.")
        try:
            return self._fernet.decrypt(item.ciphertext).decode("utf-8")
        except InvalidToken as exc:
            raise CredentialNotFoundError("Credential cannot be decrypted.") from exc

    def delete(self, session_id: str, provider: ProviderName) -> None:
        with self._lock:
            self._items.pop((session_id, provider), None)

    def contains_plaintext(self, plaintext: str) -> bool:
        needle = plaintext.encode("utf-8")
        with self._lock:
            return any(needle in item.ciphertext for item in self._items.values())
