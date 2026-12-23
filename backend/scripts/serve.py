"""Container startup with optional migration for hosts without pre-deploy jobs."""
import os
import sys


def main():
    if os.getenv("MIGRATE_ON_STARTUP", "false").lower() == "true":
        from scripts.migrate import main as migrate

        migrate()
    # Replace PID 1 so Uvicorn receives termination signals directly.
    os.execvp(sys.executable, [sys.executable, "-m", "uvicorn", "app.main:app",
                             "--host", "0.0.0.0", "--port", os.getenv("PORT") or "8000"])


if __name__ == "__main__":
    main()
