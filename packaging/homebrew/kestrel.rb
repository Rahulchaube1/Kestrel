class Kestrel < Formula
  desc "Ultra-lightweight Rust runtime for Agentic Post-Training (CoW Sandboxes, Zero-Collapse Shield, Zero-GIL Router)"
  homepage "https://github.com/Rahulchaube1/Kestrel"
  url "https://github.com/Rahulchaube1/Kestrel/archive/refs/tags/v0.1.0.tar.gz"
  license "Apache-2.0"
  head "https://github.com/Rahulchaube1/Kestrel.git", branch: "main"

  depends_on "rust" => :build

  def install
    system "cargo", "install", *std_cargo_args(path: "crates/kestrel-cli")
  end

  test do
    assert_match "kestrel", shell_output("#{bin}/kestrel --version")
  end
end
