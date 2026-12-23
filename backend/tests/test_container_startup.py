"""Ensure migrations finish successfully before admitting API traffic."""
import os
import sys
import unittest
from unittest.mock import patch

from scripts import serve


class ContainerStartupTest(unittest.TestCase):
    def test_free_startup_migrates_before_exec_and_uses_render_port(self):
        order = []
        with patch.dict(os.environ, {"MIGRATE_ON_STARTUP": "true", "PORT": "10000"}), \
                patch("scripts.migrate.main", side_effect=lambda: order.append("migration")), \
                patch.object(serve.os, "execvp", side_effect=lambda *_: order.append("exec")) as execute:
            serve.main()
        self.assertEqual(order, ["migration", "exec"])
        execute.assert_called_once_with(sys.executable, [sys.executable, "-m", "uvicorn", "app.main:app",
                                                       "--host", "0.0.0.0", "--port", "10000"])

    def test_failed_migration_never_starts_api(self):
        with patch.dict(os.environ, {"MIGRATE_ON_STARTUP": "true"}), \
                patch("scripts.migrate.main", side_effect=RuntimeError("migration_failed")), \
                patch.object(serve.os, "execvp") as execute:
            with self.assertRaisesRegex(RuntimeError, "migration_failed"):
                serve.main()
        execute.assert_not_called()

    def test_default_startup_keeps_external_predeploy_migration(self):
        with patch.dict(os.environ, {"MIGRATE_ON_STARTUP": "false", "PORT": ""}), \
                patch("scripts.migrate.main") as migrate, patch.object(serve.os, "execvp") as execute:
            serve.main()
        migrate.assert_not_called()
        self.assertEqual(execute.call_args.args[1][-1], "8000")
