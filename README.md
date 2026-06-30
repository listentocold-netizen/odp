# ODPlatform

ODPlatform is a monorepo for object-detection platform development.

## Workspace Layout

- `apps/platform` - Python core package and CLI tools.
- `apps/desktop` - Desktop application workspace.
- `apps/web-backend` - Web backend workspace.
- `apps/web-frontend` - Web frontend workspace.
- `docs` - Architecture notes and project documentation.
- `scripts` - Project automation scripts.

## Python Tooling

Workspace-level Python tool configuration lives in `pyproject.toml`.
The installable Python package configuration lives in `apps/platform/pyproject.toml`.
