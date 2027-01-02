"""credential_digest recognises a credential, and nothing else."""
from besser.utilities.credential_digest import credential_digest

SALT = b"0123456789abcdef"


def test_the_same_credentials_have_the_same_digest():
    assert credential_digest("sk-a", "demo", salt=SALT) == credential_digest("sk-a", "demo", salt=SALT)


def test_other_credentials_or_another_salt_have_another_digest():
    digests = [credential_digest(*credentials, salt=SALT) for credentials in (
        ("ab", "c"), ("a", "bc"), ("abc",), ("abc", ""), ("", "abc"), ("",), ("cl\u00e9",))]
    digests.append(credential_digest("abc", salt=b"another salt"))
    assert len(set(digests)) == len(digests)
