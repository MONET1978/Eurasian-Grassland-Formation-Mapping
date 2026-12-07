# Research Codex Skills Toolkit

Five Codex skills for GIS, remote sensing, geospatial processing, PyTorch research, scientific code review, and experiment reproducibility.

## Contents
- `.agents/skills/geospatial-data-processing/SKILL.md`
- `.agents/skills/remote-sensing-workflow/SKILL.md`
- `.agents/skills/pytorch-research/SKILL.md`
- `.agents/skills/scientific-code-review/SKILL.md`
- `.agents/skills/research-experiment-management/SKILL.md`
- `AGENTS.md` project instruction template

## Install globally (macOS)
Codex currently discovers personal skills from `~/.agents/skills`. In Terminal:

```bash
mkdir -p ~/.agents/skills
cp -R .agents/skills/* ~/.agents/skills/
```

If you prefer the legacy/user Codex home location and your Codex build scans it, confirm against current Codex docs before relying on it. The current documented personal directory is `~/.agents/skills`.

## Install for one project
Copy the `.agents/skills` directory into the project root. Keep `AGENTS.md` in the project root and merge its guidance with any existing file rather than overwriting it.

```bash
mkdir -p /path/to/project/.agents/skills
cp -R .agents/skills/* /path/to/project/.agents/skills/
```

## Use in Codex
- Open the project in VS Code with Codex.
- Run `/skills` to inspect available skills.
- Explicitly invoke with `$scientific-code-review`, `$geospatial-data-processing`, `$remote-sensing-workflow`, `$pytorch-research`, or `$research-experiment-management`.
- Skills can also be selected implicitly when the task matches their descriptions.
- If not visible, restart Codex and run `/skills` again.

## Safety
These are instruction packs, not executable code. They do not install Python packages, connect to servers, or change your API configuration. Review instructions before use. No API keys or credentials are included.
