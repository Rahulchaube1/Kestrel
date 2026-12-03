# Publishing Kestrel Everywhere (Multi-Registry Release & Launch Playbook)

Kestrel ships with a fully automated multi-channel release workflow in [`.github/workflows/release.yml`](../.github/workflows/release.yml).
Push one semver tag (`git tag v0.1.0 && git push origin v0.1.0`) to simultaneously publish across **6 ecosystems**.

---

## 1. One-Time GitHub Repository Secrets Setup

Go to **GitHub -> `Rahulchaube1/Kestrel` -> Settings -> Secrets and variables -> Actions -> New repository secret** and add whichever channels you want automated:

| Secret Name | Registry / Marketplace | How to Generate |
|---|---|---|
| `PYPI_API_TOKEN` | **PyPI** (`pip install kestrel-rl`) | https://pypi.org/manage/account/token/ (scope: entire account on first publish, then project `kestrel-rl`) |
| `CARGO_REGISTRY_TOKEN` | **crates.io** (`cargo install kestrel-cli`) | https://crates.io/settings/tokens (`publish-new` + `publish-update`) |
| `VSCE_PAT` | **VS Code Marketplace** (`rahulchaube1.kestrel-rl`) | Azure DevOps PAT with `Marketplace -> Manage` scope + create publisher at https://marketplace.visualstudio.com/manage |
| `OVSX_PAT` | **Open VSX Registry** (Cursor, Windsurf, VSCodium, Theia) | https://open-vsx.org/user-settings/tokens + create namespace `rahulchaube1` |
| *(Automatic)* | **GitHub Releases & GHCR** (`ghcr.io/rahulchaube1/kestrel`) | Built-in `GITHUB_TOKEN` — zero extra setup needed! |

---

## 2. Trigger Automated Multi-Channel Release

```bash
git tag -a v0.1.0 -m "Kestrel v0.1.0 — CoW Sandboxes, Zero-Collapse Shield, Zero-GIL Router"
git push origin v0.1.0
```

This builds & publishes:
1. **GitHub Releases**: Linux `x86_64` & macOS `aarch64` single-binary tarballs + SHA256SUMS + `.vsix` + Python wheel/sdist.
2. **PyPI**: `kestrel-rl` (`pip install kestrel-rl`).
3. **crates.io**: `kestrel-protocol`, `kestrel-profiler`, `kestrel-router`, `kestrel-sandbox`, `kestrel-cli`.
4. **VS Code Marketplace**: `rahulchaube1.kestrel-rl`.
5. **Open VSX Registry**: `rahulchaube1.kestrel-rl` (instantly searchable inside Cursor, Windsurf, VSCodium, and Eclipse Theia).
6. **GitHub Container Registry (GHCR)**: `docker pull ghcr.io/rahulchaube1/kestrel:v0.1.0` (~25 MB container!).

---

## 3. Manual Local Publishing Commands (If Publishing Before Tagging)

### VS Code Marketplace & Open VSX
```bash
cd editors/vscode
npx @vscode/vsce package                    # Creates kestrel-rl-0.1.0.vsix
npx @vscode/vsce publish -p "$VSCE_PAT"     # Publish to Visual Studio Marketplace
npx ovsx publish -p "$OVSX_PAT"             # Publish to Open VSX Registry
```

### PyPI (`kestrel-rl`)
```bash
uv build                                    # Builds dist/kestrel_rl-0.1.0-py3-none-any.whl + .tar.gz
uv publish --token "$PYPI_API_TOKEN"
```

### crates.io
```bash
for crate in kestrel-protocol kestrel-profiler kestrel-router kestrel-sandbox kestrel-cli; do
  cargo publish -p "$crate"
  sleep 15
done
```

### Homebrew Tap
Create a GitHub repo named `Rahulchaube1/homebrew-tap`, copy [`packaging/homebrew/kestrel.rb`](../packaging/homebrew/kestrel.rb) to `Formula/kestrel.rb` (adding the release tarball `sha256`), and users install with:
```bash
brew tap rahulchaube1/tap && brew install kestrel
```

---

## 4. High-Signal Community Launch Checklist

Once `v0.1.0` is live, share real reproducible benchmarks (developers star repos they can verify in 30 seconds):

- **Show HN (Hacker News):**
  > **Title:** `Show HN: Kestrel – A 5.1 MB Rust runtime for Agentic RL (0.15ms OverlayFS CoW forks, TBDL shield)`
  > Link directly to `https://github.com/Rahulchaube1/Kestrel` with a concise top comment summarizing the Linux `CLONE_NEWUSER` + tmpfs-backed OverlayFS + Seccomp-BPF architecture and exact 3,560× benchmark reproduction command.
- **Reddit:** `r/LocalLLaMA`, `r/MachineLearning` (`[P]` tag), and `r/rust` (highlight the single-threaded `poll(2)` OverlayFS namespace worker + raw seccomp-BPF bytecode filter).
- **X / Twitter & LinkedIn:** Attach `assets/kestrel-benchmarks-dark.png` (or `assets/kestrel-benchmarks-light.png`) + a 20-second terminal recording of `kestrel-rl preflight` & `kestrel-rl bench`.
- **Awesome Lists & Directories:** Submit PRs to `awesome-llm-post-training`, `awesome-rust`, `awesome-ai-agents`, and post in TRL / vLLM / SGLang / Unsloth community Discord channels.
