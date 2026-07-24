"""Local Gradio launch helpers."""

import os


def ensure_localhost_proxy_bypass():
    """Prevent global HTTP proxies from intercepting Gradio's local self-check."""
    local_hosts = ("127.0.0.1", "localhost", "::1")
    for variable in ("NO_PROXY", "no_proxy"):
        values = [
            item.strip() for item in os.environ.get(variable, "").split(",")
            if item.strip()
        ]
        known = {item.lower() for item in values}
        for host in local_hosts:
            if host.lower() not in known:
                values.append(host)
                known.add(host.lower())
        os.environ[variable] = ",".join(values)
