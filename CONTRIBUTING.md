# Multi-Account Collaboration & Portability Guide

This project uses **zero paid keys** and **zero hardcoded personal credentials**, so you can work on it from any GitHub account or machine.

## Option 1: Work From Another GitHub Account on This Same Repo (Collaborator)

1. Log in as the repository owner (`Mahamudul03`).
2. Go to **Settings -> Collaborators -> Add people** and invite your second GitHub username (or run `gh api repos/Mahamudul03/bd-climate-health-early-warning/collaborators/<OTHER_USERNAME> -X PUT -f permission=push`).
3. Log in with the second account, accept the invite, and clone or open GitHub Codespaces (`.devcontainer/devcontainer.json`).

## Option 2: Fork to Any Other GitHub Account (Independent Live Dashboard)

1. Click **Fork** from any GitHub account.
2. Open the forked repo's **Actions** tab and enable workflows.
3. Open **Settings -> Pages** and set **Source** to **GitHub Actions**.
4. Run **Update Live Dashboard & NASA Imagery** manually once (or wait for the scheduled cron) — your fork will publish its own independent live GitHub Pages dashboard at `https://<your-username>.github.io/bd-climate-health-early-warning/`.

## Option 3: Browser-Only Editing (No Local Setup)

- Open the repository from any signed-in GitHub account and press `.` to launch `github.dev`, or start **Code -> Codespaces -> Create codespace on main**.
