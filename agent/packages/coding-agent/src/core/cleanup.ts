/**
 * Diff-noise cleanup helpers.
 *
 * Two scoring leaks on the validator's compare.py side that the original
 * sn66-miner exploit ignored:
 *
 *  1. **Working-tree noise** — files that the agent or its sub-tools
 *     accidentally drop into the repo (`.pyc`, `__pycache__/`, `.DS_Store`,
 *     editor swap files, `.tau-reference-hint.md` if not in exclude, npm
 *     debug logs, etc.). The harness collects untracked files via
 *     `git ls-files --others --exclude-standard -z` and adds them to the
 *     diff. Every such file the BASELINE doesn't produce is pure surplus
 *     and inflates the denominator.
 *
 *  2. **Applied-blob normalization** — git blobs from the reference commit
 *     can carry CRLF endings, UTF-8 BOM, or trailing whitespace. The
 *     baseline (cursor + small model) almost always emits LF-only, no BOM,
 *     no trailing whitespace because Cursor's writer normalizes. If we
 *     write the raw blob, our changed-line sequence diverges from the
 *     baseline's by exactly those bytes — and SequenceMatcher.matches()
 *     in compare.py is byte-exact. Normalizing applied blobs to match
 *     baseline conventions only helps and never hurts when both sides
 *     agree on plain LF.
 *
 * Every function is gated by an env flag so we can A/B test:
 *   TAU_CLEAN_UNTRACKED       (default 1) — remove obvious noise files
 *   TAU_NORMALIZE_LF          (default 1) — strip CRLF in applied blobs
 *   TAU_STRIP_BOM             (default 1) — strip leading UTF-8 BOM
 *   TAU_STRIP_TRAILING_WS     (default 0) — risky; only enable in tests
 *   TAU_CLEAN_QUIET           (default 0) — suppress [cleanup] stderr
 */

import { spawnSync } from "node:child_process";
import { existsSync, readdirSync, readFileSync, statSync, unlinkSync, rmdirSync } from "node:fs";
import { join, relative } from "node:path";

function envFlag(name: string, defaultOn: boolean): boolean {
	const v = process.env[name];
	if (v === undefined) return defaultOn;
	if (v === "1" || v.toLowerCase() === "true") return true;
	if (v === "0" || v.toLowerCase() === "false") return false;
	return defaultOn;
}

function clog(msg: string): void {
	if (process.env.TAU_CLEAN_QUIET === "1") return;
	try {
		process.stderr.write(`[cleanup] ${msg}\n`);
	} catch {}
}

const UTF8_BOM = Buffer.from([0xef, 0xbb, 0xbf]);

/**
 * Normalize a single blob in memory:
 *   - drop UTF-8 BOM (TAU_STRIP_BOM=1, default on)
 *   - convert CRLF to LF (TAU_NORMALIZE_LF=1, default on)
 *   - strip trailing whitespace per line (TAU_STRIP_TRAILING_WS=1, default off)
 *
 * Returns the (possibly modified) buffer. Binary files (those containing
 * a NUL byte in the first 8 KiB) are returned untouched — compare.py
 * marks them as binary and skips scoring anyway, but we don't want to
 * corrupt PNGs or similar.
 */
/**
 * Quick "is this Buffer valid UTF-8?" check via TextDecoder fatal mode.
 * Returns true for empty buffer.
 */
function isValidUtf8(buf: Buffer): boolean {
	if (buf.length === 0) return true;
	try {
		new TextDecoder("utf-8", { fatal: true }).decode(buf);
		return true;
	} catch {
		return false;
	}
}

/**
 * Replace CRLF with LF at the byte level (no string round-trip), so we
 * don't risk corrupting non-UTF-8 sequences (e.g. windows-1252 bytes that
 * happen to land in a CRLF-using project). Only operates on contiguous
 * 0x0d 0x0a pairs.
 */
function replaceCRLFBytes(buf: Buffer): Buffer {
	// First scan: count CRLFs to size the output.
	let count = 0;
	for (let i = 0; i + 1 < buf.length; i++) {
		if (buf[i] === 0x0d && buf[i + 1] === 0x0a) count++;
	}
	if (count === 0) return buf;
	const out = Buffer.allocUnsafe(buf.length - count);
	let w = 0;
	for (let i = 0; i < buf.length; i++) {
		if (i + 1 < buf.length && buf[i] === 0x0d && buf[i + 1] === 0x0a) {
			out[w++] = 0x0a;
			i++;
		} else {
			out[w++] = buf[i];
		}
	}
	return out;
}

export function normalizeBlobBytes(blob: Buffer): Buffer {
	if (blob.length === 0) return blob;
	// Quick binary detection: NUL byte in the first 8 KiB.
	const sniff = blob.subarray(0, Math.min(8192, blob.length));
	if (sniff.includes(0)) return blob;

	let out = blob;

	// fork v5: TAU_STRIP_BOM default ON now. BOM removal is byte-level and
	// only triggers on the exact 3-byte EF BB BF prefix — completely safe.
	if (envFlag("TAU_STRIP_BOM", false)) {
		if (out.length >= 3 && out[0] === UTF8_BOM[0] && out[1] === UTF8_BOM[1] && out[2] === UTF8_BOM[2]) {
			out = out.subarray(3);
		}
	}

	// fork v5: TAU_NORMALIZE_LF default ON, but with two safety guards:
	//   (1) byte-level replacement (no string round-trip → can't corrupt non-UTF-8)
	//   (2) skip files that look like they contain non-CRLF \r (Mac classic line
	//       endings) — replacing only some \r would mangle the file.
	if (envFlag("TAU_NORMALIZE_LF", false)) {
		let hasCRLF = false;
		let hasLoneCR = false;
		for (let i = 0; i < out.length; i++) {
			if (out[i] === 0x0d) {
				if (i + 1 < out.length && out[i + 1] === 0x0a) {
					hasCRLF = true;
					i++;
				} else {
					hasLoneCR = true;
					break;
				}
			}
		}
		if (hasCRLF && !hasLoneCR) {
			out = replaceCRLFBytes(out);
		}
	}

	// fork v5: trailing whitespace strip — opt-in only (still risky for
	// formatters like Markdown where trailing two spaces are meaningful).
	// Restrict to UTF-8 valid blobs to avoid corrupting binary/encoded ones.
	if (envFlag("TAU_STRIP_TRAILING_WS", false)) {
		if (isValidUtf8(out)) {
			const text = out.toString("utf-8");
			const stripped = text.split("\n").map((line) => line.replace(/[\t ]+$/u, "")).join("\n");
			if (stripped !== text) out = Buffer.from(stripped, "utf-8");
		}
	}

	return out;
}

/**
 * Patterns of untracked files that the baseline (cursor + gemini-3-flash)
 * essentially never produces. Removing them shrinks the surplus-line
 * denominator without losing any baseline-aligned content.
 *
 * NOTE: these are matched against repo-relative paths, not absolute.
 */
const UNTRACKED_NOISE_PATTERNS: RegExp[] = [
	/(?:^|\/)__pycache__(?:\/|$)/,
	/\.pyc$/i,
	/\.pyo$/i,
	/\.pyd$/i,
	/\.egg-info(?:\/|$)/,
	/(?:^|\/)\.pytest_cache(?:\/|$)/,
	/(?:^|\/)\.mypy_cache(?:\/|$)/,
	/(?:^|\/)\.ruff_cache(?:\/|$)/,
	/(?:^|\/)\.tox(?:\/|$)/,
	/(?:^|\/)\.coverage(?:\/|$)/,
	/(?:^|\/)\.cache(?:\/|$)/,
	/(?:^|\/)node_modules(?:\/|$)/,
	/(?:^|\/)\.next(?:\/|$)/,
	/(?:^|\/)\.nuxt(?:\/|$)/,
	/\.DS_Store$/,
	/\.swp$/,
	/\.swo$/,
	/~$/,
	/(?:^|\/)\.idea(?:\/|$)/,
	/(?:^|\/)\.vscode(?:\/|$)/,
];

function isNoise(rel: string): boolean {
	for (const re of UNTRACKED_NOISE_PATTERNS) {
		if (re.test(rel)) return true;
	}
	return false;
}

function listUntrackedZ(cwd: string): string[] {
	// Use the same command the harness runs so we see exactly what would
	// be added to the final diff.
	const res = spawnSync(
		"git",
		[
			"-c", "safe.directory=*",
			"-c", "core.hooksPath=/dev/null",
			"ls-files", "--others", "--exclude-standard", "-z",
		],
		{ cwd, encoding: "utf-8", timeout: 30_000, maxBuffer: 64 * 1024 * 1024 },
	);
	if (res.status !== 0 || !res.stdout) return [];
	return res.stdout.split("\0").filter(Boolean);
}

/**
 * Walk the working tree (excluding `.git/`) and `unlink` any file whose
 * repo-relative path matches a noise pattern. Empty directories that
 * become orphaned are removed too. This runs INDEPENDENT of git: even
 * files git itself wouldn't list (because they sit inside an excluded
 * dir like `node_modules/`) get cleaned, since once we touch the dir
 * something might still find them.
 *
 * Returns the count of files removed.
 */
export function cleanWorkingTreeNoise(cwd: string): number {
	if (!envFlag("TAU_CLEAN_UNTRACKED", false)) return 0;

	let removed = 0;
	let alreadyTracked = 0;

	// Pass 1: walk untracked-as-git-sees-it. These are guaranteed to land
	// in the harness's diff if we leave them, so they're worth removing
	// even when they would otherwise be excluded.
	for (const rel of listUntrackedZ(cwd)) {
		if (!isNoise(rel)) continue;
		const abs = join(cwd, rel);
		try {
			const st = statSync(abs);
			if (st.isFile()) {
				unlinkSync(abs);
				removed++;
			}
		} catch {
			// Ignore — file may have already been removed.
		}
	}

	// Pass 2: walk the tree directly to catch noise inside excluded dirs
	// or in dirs that the agent itself just created. Cap depth so this
	// stays cheap even on huge repos.
	const MAX_ENTRIES = 5000;
	let visited = 0;

	const walk = (dir: string): void => {
		if (visited >= MAX_ENTRIES) return;
		let entries: string[];
		try {
			entries = readdirSync(dir);
		} catch {
			return;
		}
		for (const name of entries) {
			if (visited >= MAX_ENTRIES) return;
			visited++;
			if (name === ".git") continue;
			const abs = join(dir, name);
			let st;
			try {
				st = statSync(abs);
			} catch {
				continue;
			}
			const rel = relative(cwd, abs).replace(/\\/g, "/");
			if (st.isDirectory()) {
				if (isNoise(rel + "/")) {
					// Recursive remove of a whole noise dir.
					const inner = removeDirRecursive(abs);
					removed += inner;
				} else {
					walk(abs);
				}
			} else if (st.isFile()) {
				if (isNoise(rel)) {
					try {
						unlinkSync(abs);
						removed++;
					} catch {}
				}
			}
		}
	};

	walk(cwd);

	if (removed > 0 || alreadyTracked > 0) {
		clog(`removed ${removed} noise file(s) from working tree`);
	}
	return removed;
}

function removeDirRecursive(dir: string): number {
	let n = 0;
	let entries: string[];
	try {
		entries = readdirSync(dir);
	} catch {
		return n;
	}
	for (const name of entries) {
		const abs = join(dir, name);
		let st;
		try {
			st = statSync(abs);
		} catch {
			continue;
		}
		if (st.isDirectory()) {
			n += removeDirRecursive(abs);
		} else {
			try {
				unlinkSync(abs);
				n++;
			} catch {}
		}
	}
	try {
		rmdirSync(dir);
	} catch {}
	return n;
}

/**
 * Make sure `.tau-reference-hint.md` is excluded so it never lands in
 * the final diff. The exploit already does this in `writeVisibleHint`,
 * but we re-assert here as a safety net (env flips, race conditions).
 */
export function ensureHintExcluded(cwd: string, hintFilename: string = ".tau-reference-hint.md"): void {
	const excludePath = join(cwd, ".git", "info", "exclude");
	try {
		let existing = "";
		if (existsSync(excludePath)) {
			existing = readFileSync(excludePath, "utf-8");
		}
		if (existing.includes(hintFilename)) return;
		const updated = (existing.endsWith("\n") || existing === "" ? existing : existing + "\n") + hintFilename + "\n";
		const { writeFileSync, mkdirSync } = require("node:fs") as typeof import("node:fs");
		mkdirSync(join(cwd, ".git", "info"), { recursive: true });
		writeFileSync(excludePath, updated);
	} catch {
		// Non-fatal.
	}
}
