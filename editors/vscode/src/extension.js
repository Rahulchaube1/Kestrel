"use strict";

const vscode = require("vscode");
const http = require("http");
const https = require("https");

/** @type {vscode.Terminal | undefined} */
let daemonTerminal;
/** @type {vscode.WebviewPanel | undefined} */
let dashboardPanel;
/** @type {NodeJS.Timeout | undefined} */
let pollTimer;

function getConfig() {
  const cfg = vscode.workspace.getConfiguration("kestrel");
  return {
    daemonUrl: (cfg.get("daemonUrl", "http://127.0.0.1:7890") || "http://127.0.0.1:7890").replace(/\/$/, ""),
    cliCommand: cfg.get("cliCommand", "kestrel-rl") || "kestrel-rl",
    pollIntervalMs: Math.max(1000, Number(cfg.get("pollIntervalMs", 3000)) || 3000),
  };
}

function fetchJson(urlStr, timeoutMs = 1500) {
  return new Promise((resolve, reject) => {
    const lib = urlStr.startsWith("https://") ? https : http;
    const req = lib.get(urlStr, { timeout: timeoutMs }, (res) => {
      let body = "";
      res.on("data", (chunk) => (body += chunk));
      res.on("end", () => {
        if (res.statusCode && res.statusCode >= 200 && res.statusCode < 300) {
          try {
            resolve(JSON.parse(body));
          } catch (err) {
            reject(err);
          }
        } else {
          reject(new Error(`HTTP ${res.statusCode}`));
        }
      });
    });
    req.on("timeout", () => {
      req.destroy();
      reject(new Error("timeout"));
    });
    req.on("error", reject);
  });
}

class KestrelTreeItem extends vscode.TreeItem {
  constructor(label, description, collapsibleState, iconId, command, children) {
    super(label, collapsibleState);
    this.description = description;
    if (iconId) {
      this.iconPath = new vscode.ThemeIcon(iconId);
    }
    if (command) {
      this.command = command;
    }
    this.children = children || [];
  }
}

class KestrelOverviewProvider {
  constructor() {
    this._onDidChangeTreeData = new vscode.EventEmitter();
    this.onDidChangeTreeData = this._onDidChangeTreeData.event;
    this.telemetry = null;
    this.connected = false;
  }

  update(telemetry, connected) {
    this.telemetry = telemetry;
    this.connected = connected;
    this._onDidChangeTreeData.fire();
  }

  getTreeItem(element) {
    return element;
  }

  getChildren(element) {
    if (element) {
      return element.children;
    }

    const actions = new KestrelTreeItem(
      "Quick Actions",
      "",
      vscode.TreeItemCollapsibleState.Expanded,
      "rocket",
      null,
      [
        new KestrelTreeItem("Run Zero-Collapse Pre-Flight", "TBDL + KL + Security", vscode.TreeItemCollapsibleState.None, "shield", {
          command: "kestrel.preflight",
          title: "Run Pre-Flight",
        }),
        new KestrelTreeItem("Open Mission Control", "Live Web Dashboard", vscode.TreeItemCollapsibleState.None, "dashboard", {
          command: "kestrel.openDashboard",
          title: "Open Dashboard",
        }),
        new KestrelTreeItem("Benchmark CoW Sandboxes", "OverlayFS vs Copy", vscode.TreeItemCollapsibleState.None, "flame", {
          command: "kestrel.benchSandbox",
          title: "Benchmark",
        }),
        new KestrelTreeItem("Initialize kestrel.yaml", "Starter Config", vscode.TreeItemCollapsibleState.None, "new-file", {
          command: "kestrel.initConfig",
          title: "Init Config",
        }),
      ]
    );

    if (!this.connected || !this.telemetry) {
      const offline = new KestrelTreeItem(
        "Daemon Offline",
        "Click to start",
        vscode.TreeItemCollapsibleState.None,
        "debug-disconnect",
        { command: "kestrel.startDaemon", title: "Start Kestrel Daemon" }
      );
      return [offline, actions];
    }

    const t = this.telemetry;
    const rec = (t.profiler && t.profiler.recommendation) || {};
    const router = t.router || {};
    const latestGuard =
      Array.isArray(t.guardian_history) && t.guardian_history.length > 0
        ? t.guardian_history[t.guardian_history.length - 1]
        : null;

    const runtimeNode = new KestrelTreeItem(
      `Runtime v${t.version}`,
      `LIVE · up ${t.uptime_secs}s`,
      vscode.TreeItemCollapsibleState.Expanded,
      "pass-filled",
      null,
      [
        new KestrelTreeItem("Sandbox Backend", String(t.sandbox_backend), vscode.TreeItemCollapsibleState.None, "layers"),
        new KestrelTreeItem(
          "CoW Fork Latency",
          `${Number(t.mean_fork_ms || 0).toFixed(2)} ms (${t.total_forks} forks / ${t.total_tree_branches} branches)`,
          vscode.TreeItemCollapsibleState.None,
          "zap"
        ),
        new KestrelTreeItem(
          "Snapshots / Active",
          `${t.snapshots_count} snapshots · ${t.active_sandboxes} active`,
          vscode.TreeItemCollapsibleState.None,
          "database"
        ),
      ]
    );

    const profilerNode = new KestrelTreeItem(
      "5-Stage Bottleneck Profiler",
      `GPU ${Number((t.profiler && t.profiler.gpu_utilization_efficiency_pct) || 0).toFixed(1)}%`,
      vscode.TreeItemCollapsibleState.Expanded,
      "pulse",
      null,
      [
        new KestrelTreeItem(
          "Dominant Stage",
          `${rec.dominant_stage || "idle"} (${Number(rec.dominant_share_pct || 0).toFixed(1)}%)`,
          vscode.TreeItemCollapsibleState.None,
          "graph-line"
        ),
        new KestrelTreeItem(
          "Auto-Tuner",
          rec.summary || "Waiting for step telemetry",
          vscode.TreeItemCollapsibleState.None,
          "sparkle"
        ),
      ]
    );

    const routerNode = new KestrelTreeItem(
      "Zero-GIL Radix Router",
      `${router.healthy_workers || 0}/${router.total_workers || 0} healthy`,
      vscode.TreeItemCollapsibleState.Expanded,
      "globe",
      null,
      [
        new KestrelTreeItem(
          "KV Prefix Hit Rate",
          `${(Number(router.prefix_hit_rate || 0) * 100).toFixed(1)}% (${Number(router.estimated_kv_tokens_saved || 0).toLocaleString()} tok saved)`,
          vscode.TreeItemCollapsibleState.None,
          "symbol-keyword"
        ),
        new KestrelTreeItem(
          "Stragglers / Spot Failovers",
          `${router.stragglers_cut || 0} cut · ${router.spot_failovers || 0} failovers`,
          vscode.TreeItemCollapsibleState.None,
          "shield"
        ),
      ]
    );

    const guardNode = new KestrelTreeItem(
      "Zero-Collapse Guardian",
      latestGuard ? latestGuard.status : "ARMED",
      vscode.TreeItemCollapsibleState.Collapsed,
      latestGuard && latestGuard.status === "ROLLBACK_REQUIRED" ? "warning" : "verified",
      null,
      latestGuard
        ? [
            new KestrelTreeItem("Latest Step", `#${latestGuard.step}`, vscode.TreeItemCollapsibleState.None, "milestone"),
            new KestrelTreeItem(
              "Train-Rollout KL",
              Number(latestGuard.kl_train_rollout || 0).toFixed(5),
              vscode.TreeItemCollapsibleState.None,
              "graph"
            ),
            new KestrelTreeItem(
              "Entropy / Reward",
              `H=${Number(latestGuard.entropy || 0).toFixed(3)} · R=${Number(latestGuard.reward_mean || 0).toFixed(3)}`,
              vscode.TreeItemCollapsibleState.None,
              "beaker"
            ),
            new KestrelTreeItem(
              "Action",
              latestGuard.action_taken || "Healthy — no intervention",
              vscode.TreeItemCollapsibleState.None,
              "info"
            ),
          ]
        : [new KestrelTreeItem("Status", "Waiting for RL step metrics", vscode.TreeItemCollapsibleState.None, "info")]
    );

    return [runtimeNode, profilerNode, routerNode, guardNode, actions];
  }
}

function buildDashboardHtml(daemonUrl) {
  return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Kestrel Mission Control</title>
<style>
  html, body { margin: 0; padding: 0; width: 100%; height: 100%; background: #070a10; color: #e2e8f0; font-family: system-ui, sans-serif; overflow: hidden; }
  iframe { border: none; width: 100%; height: 100vh; display: block; }
  .banner { padding: 10px 16px; background: #0e1420; border-bottom: 1px solid #1e293b; font-size: 12px; display: flex; justify-content: space-between; align-items: center; }
  .banner span { color: #94a3b8; }
  .banner strong { color: #ff8c24; }
</style>
</head>
<body>
  <div class="banner">
    <div><strong>KESTREL MISSION CONTROL</strong> <span>· Live Rust Daemon Telemetry (${daemonUrl})</span></div>
    <span>Auto-refreshing every 750ms</span>
  </div>
  <iframe src="${daemonUrl}/" title="Kestrel Mission Control"></iframe>
</body>
</html>`;
}

function runInTerminal(name, command) {
  const term = vscode.window.createTerminal({ name });
  term.show();
  term.sendText(command, true);
  return term;
}

/**
 * @param {vscode.ExtensionContext} context
 */
function activate(context) {
  const provider = new KestrelOverviewProvider();
  vscode.window.registerTreeDataProvider("kestrel.overview", provider);

  const statusBar = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Right, 120);
  statusBar.command = "kestrel.openDashboard";
  statusBar.text = "$(zap) Kestrel: Connecting...";
  statusBar.tooltip = "Open Kestrel Mission Control Dashboard";
  statusBar.show();
  context.subscriptions.push(statusBar);

  async function refreshTelemetry() {
    const { daemonUrl } = getConfig();
    try {
      const data = await fetchJson(`${daemonUrl}/v1/telemetry`);
      provider.update(data, true);
      const forkMs = Number(data.mean_fork_ms || 0).toFixed(2);
      const gpuEff = Number((data.profiler && data.profiler.gpu_utilization_efficiency_pct) || 100).toFixed(0);
      statusBar.text = `$(zap) Kestrel: ${forkMs}ms CoW · GPU ${gpuEff}%`;
      statusBar.backgroundColor = undefined;
    } catch (_err) {
      provider.update(null, false);
      statusBar.text = "$(circle-slash) Kestrel: Offline";
    }
  }

  context.subscriptions.push(
    vscode.commands.registerCommand("kestrel.refresh", refreshTelemetry),
    vscode.commands.registerCommand("kestrel.preflight", () => {
      const { cliCommand } = getConfig();
      runInTerminal("Kestrel Pre-Flight", `${cliCommand} preflight --precision fp8_e4m3`);
    }),
    vscode.commands.registerCommand("kestrel.benchSandbox", () => {
      const { cliCommand } = getConfig();
      runInTerminal("Kestrel Benchmark", `${cliCommand} bench --files 500 --forks 16 --tree-branches 8`);
    }),
    vscode.commands.registerCommand("kestrel.initConfig", () => {
      const { cliCommand } = getConfig();
      runInTerminal("Kestrel Init", `${cliCommand} init`);
    }),
    vscode.commands.registerCommand("kestrel.startDaemon", () => {
      const { cliCommand } = getConfig();
      if (daemonTerminal) {
        daemonTerminal.dispose();
      }
      daemonTerminal = runInTerminal("Kestrel Daemon", `${cliCommand} daemon --host 127.0.0.1 --port 7890`);
      setTimeout(refreshTelemetry, 1500);
    }),
    vscode.commands.registerCommand("kestrel.stopDaemon", () => {
      if (daemonTerminal) {
        daemonTerminal.dispose();
        daemonTerminal = undefined;
        vscode.window.showInformationMessage("Kestrel daemon terminal stopped.");
      } else {
        vscode.window.showInformationMessage("No Kestrel daemon terminal is active in this window.");
      }
      setTimeout(refreshTelemetry, 500);
    }),
    vscode.commands.registerCommand("kestrel.openDashboard", () => {
      const { daemonUrl } = getConfig();
      if (dashboardPanel) {
        dashboardPanel.reveal(vscode.ViewColumn.One);
      } else {
        dashboardPanel = vscode.window.createWebviewPanel(
          "kestrelDashboard",
          "Kestrel Mission Control",
          vscode.ViewColumn.One,
          { enableScripts: true, retainContextWhenHidden: true }
        );
        dashboardPanel.onDidDispose(() => {
          dashboardPanel = undefined;
        });
      }
      dashboardPanel.webview.html = buildDashboardHtml(daemonUrl);
    })
  );

  refreshTelemetry();
  const { pollIntervalMs } = getConfig();
  pollTimer = setInterval(refreshTelemetry, pollIntervalMs);
  context.subscriptions.push({
    dispose: () => {
      if (pollTimer) {
        clearInterval(pollTimer);
      }
    },
  });
}

function deactivate() {
  if (pollTimer) {
    clearInterval(pollTimer);
  }
}

module.exports = { activate, deactivate };
