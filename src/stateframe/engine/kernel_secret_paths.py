"""Filename rules shared by work copies and mutation input admission."""
from __future__ import annotations

from fnmatch import fnmatchcase
from os.path import splitext

# Credential stores. Matched case-insensitively by directory name at any depth.
SECRET_DIRS = frozenset({
    ".env", ".secrets", ".ssh", ".aws", ".gnupg", ".kube", ".azure", ".docker", ".password-store",
})
# Credential dirs that are only secret under a known parent (a bare "gcloud" or "gh" can be source).
SECRET_NESTED_DIRS = frozenset({(".config", "gcloud"), (".config", "gh")})
# Committed templates that document variables without holding values.
SECRET_TEMPLATE_NAMES = frozenset({
    ".env.example", ".env.sample", ".env.template", ".env.dist",
    ".envrc.example", ".envrc.sample", ".envrc.template", ".envrc.dist", ".dev.vars.example",
    "example.tfvars", "sample.tfvars", "template.tfvars", "example.tfvars.json",
})
SECRET_GLOBS = (
    ".env", ".env.*", "*.pem", "*.key", "id_rsa*", "id_dsa*", "id_ecdsa*", "id_ed25519*",
    "*.p12", "*.pfx", ".netrc", ".npmrc", ".pypirc", "credentials", "credentials.json",
    ".git-credentials", "secrets.json", "secrets.yaml", "secrets.yml", "secrets.toml",
    "*.secret", "*.secrets",
    # Shell and local service environments
    ".envrc", ".envrc.*", ".dev.vars", ".dev.vars.*",
    # Database, web and mail logins
    ".pgpass", "pgpass.conf", ".pg_service.conf", ".my.cnf", ".mylogin.cnf",
    ".htpasswd", ".htdigest", "_netrc", ".msmtprc",
    # Private keys and key stores
    "*.jks", "*.jceks", "*.bks", "*.keystore", "*.pkcs12", "*.p8", "*.ppk", "*.pvk", "ssh_host_*_key",
    "*.kdb", "*.kdbx", "*.keychain", "*.keychain-db", "*.ovpn", "keystore.properties", "key.properties",
    # Terraform state, saved plans, variables and CLI tokens
    "*.tfstate", "*.tfstate.*", "*.tfplan", "tfplan", "*.tfvars", "*.tfvars.json", ".terraformrc", "terraform.rc",
    # Cloud, container and hosted-service accounts
    "service-account*.json", "service_account*.json", "serviceaccount*.json", "*-firebase-adminsdk-*.json",
    ".boto", ".s3cfg", ".passwd-s3fs", "rclone.conf", "*.publishsettings", ".databrickscfg",
    "kubeconfig", "*.kubeconfig", "kubeconfig.yaml", "kubeconfig.yml", ".dockercfg", ".dockerconfigjson",
    ".vault-token", ".vault_pass", ".vault_pass.txt", ".sentryclirc", ".clasprc.json", "kaggle.json",
    ".ftpconfig", "sftp-config.json",
    # Left out because they are usually ordinary project files: *.env, auth.json, .yarnrc.yml, pip.conf,
    # settings.xml, gradle.properties, nuget.config, google-services.json, *.crt, *.cer, *.asc and *.gpg.
)
# Data/config files whose name mentions a secret or credential (client_secret.json, credentials.yaml,
# aws_credentials.ini). Source modules are exempted by the suffix guard below, never by these rules.
SECRET_NAME_GLOBS = ("*secret*", "*credential*")
# Same idea for git pathspecs, which cannot apply the suffix guard: only data/config extensions.
_DATA_SUFFIXES = ("json", "yaml", "yml", "toml", "ini", "cfg", "conf", "env", "txt", "xml", "properties")
SECRET_PATHSPEC_GLOBS = SECRET_GLOBS + tuple(
    f"*{word}*.{suffix}" for word in ("secret", "credential") for suffix in _DATA_SUFFIXES)
_SOURCE_SUFFIXES = frozenset({
    ".py", ".pyi", ".pyw", ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".mts", ".cts",
    ".go", ".rs", ".java", ".kt", ".kts", ".scala", ".rb", ".php", ".cs", ".fs", ".fsx",
    ".c", ".h", ".cc", ".hh", ".cpp", ".hpp", ".cxx", ".hxx", ".m", ".mm", ".swift",
    ".sh", ".bash", ".zsh", ".fish", ".ps1", ".bat", ".cmd", ".pl", ".pm", ".lua",
    ".ex", ".exs", ".erl", ".hrl", ".hs", ".ml", ".mli", ".clj", ".cljs", ".cljc",
    ".dart", ".r", ".jl", ".sql", ".vue", ".svelte", ".html", ".css", ".scss",
    ".zig", ".nim", ".groovy", ".vb", ".asm", ".s", ".f", ".f90", ".pas", ".sol",
    ".tcl", ".nix", ".elm", ".lisp", ".el",
})


def is_secret_file(name: str) -> bool:
    """Match a basename against the secret-file rules."""
    name = name.casefold()
    # Prefix rules for dotenv variants and SSH keys can also match source names.
    # Keep those modules in the copy so dependent imports still resolve.
    if splitext(name)[1] in _SOURCE_SUFFIXES or name in SECRET_TEMPLATE_NAMES:
        return False
    return any(fnmatchcase(name, pattern) for pattern in SECRET_GLOBS + SECRET_NAME_GLOBS)


def is_secret_dir(name: str, parent: str = "") -> bool:
    """Match a directory name (and its parent's name, for nested stores) against the rules."""
    folded = name.casefold()
    return folded in SECRET_DIRS or (parent.casefold(), folded) in SECRET_NESTED_DIRS


def is_secret_rel(rel: str) -> bool:
    """True when any directory on a relative POSIX path, or its basename, is a credential store."""
    parts = [part for part in rel.split("/") if part]
    if not parts:
        return False
    if any(is_secret_dir(part, parts[i - 1] if i else "") for i, part in enumerate(parts[:-1])):
        return True
    return is_secret_file(parts[-1])
