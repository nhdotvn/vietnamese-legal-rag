"""Credential-free release smoke: health plus the authentication boundary."""
import argparse
import json
import urllib.error
import urllib.request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    args = parser.parse_args()
    base = args.url.rstrip("/")
    for path in ("/health/live", "/health/ready"):
        with urllib.request.urlopen(base+path, timeout=15) as response:
            if response.status != 200 or json.load(response).get("status") != "alive":
                raise RuntimeError("readiness_smoke_failed")
    with urllib.request.urlopen(base+"/auth/config", timeout=15) as response:
        if json.load(response).get("mode") != "supabase":
            raise RuntimeError("public_deployment_requires_authentication")
    try:
        urllib.request.urlopen(base+"/sessions", timeout=15)
    except urllib.error.HTTPError as error:
        if error.code != 401:
            raise RuntimeError("unexpected_authentication_status") from error
    else:
        raise RuntimeError("anonymous_session_access")
    print("Cloud smoke passed: live, ready, auth config and anonymous rejection.")


if __name__ == "__main__":
    main()
