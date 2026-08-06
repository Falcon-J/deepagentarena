import time

import pytest

from app.domain import ProviderName
from app.vault import CredentialNotFoundError, CredentialVault


def test_vault_encrypts_and_deletes_plaintext():
    vault = CredentialVault(ttl_seconds=30)
    secret = "agentarena_test_secret_89fbd18"
    vault.put("session_123", ProviderName.ALPHA_VANTAGE, secret)
    assert vault.get("session_123", ProviderName.ALPHA_VANTAGE) == secret
    assert not vault.contains_plaintext(secret)
    vault.delete("session_123", ProviderName.ALPHA_VANTAGE)
    with pytest.raises(CredentialNotFoundError):
        vault.get("session_123", ProviderName.ALPHA_VANTAGE)


def test_vault_enforces_ttl():
    vault = CredentialVault(ttl_seconds=0)
    vault.put("session_123", ProviderName.TWELVE_DATA, "abcdefgh")
    with pytest.raises(CredentialNotFoundError):
        vault.get("session_123", ProviderName.TWELVE_DATA)
