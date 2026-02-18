import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import { isInitializeRequest } from "@modelcontextprotocol/sdk/types.js";
import { z } from "zod";
import {
  readFileSync, readdirSync, writeFileSync,
  mkdirSync, existsSync, statSync,
} from "node:fs";
import { join } from "node:path";
import { randomUUID, createHash } from "node:crypto";
import express from "express";
import type { Request, Response, NextFunction } from "express";

// ── Types ��─────────────────────────────────────────────────────────────────

interface Section {
  title: string;
  content: string;
  file: string;
  lineStart: number;
  category: string;
}

interface SearchResult {
  title: string;
  file: string;
  category: string;
  score: number;
  snippet: string;
}

interface IndexEntry {
  sectionIdx: number;
  inTitle: boolean;
}

interface EmbeddingMeta {
  version: number;
  model: string;
  dimension: number;
  sourceHash: string;
  sectionCount: number;
}

interface ApiKey {
  id: string;
  key_hash: string;
  prefix: string;
  name: string;
  created_at: string;
  last_used: string | null;
  active: boolean;
}

interface KeyStore {
  keys: ApiKey[];
}

// ── Configuration ──────────────────────────────────────────────────────────

const KNOWLEDGE_BASE_DIR = join(
  import.meta.dirname ?? new URL(".", import.meta.url).pathname,
  "..",
  "knowledge_base"
);

const CACHE_DIR = join(KNOWLEDGE_BASE_DIR, ".cache");

const PORT = parseInt(process.env.PORT ?? "3000", 10);
const API_KEY = process.env.API_KEY ?? "0506fd257eab28ff530741cd12e1312fd6d36e13047513daec7f79880dee7a02";
const ALLOWED_IPS = (process.env.ALLOWED_IPS ?? "86.127.231.117,127.0.0.1,::1").split(",").map((s) => s.trim());

const EMBEDDING_API_URL = process.env.EMBEDDING_API_URL ?? "";
const EMBEDDING_API_KEY = process.env.EMBEDDING_API_KEY ?? "";
const EMBEDDING_MODEL = process.env.EMBEDDING_MODEL ?? "qwen3-embedding-8b";
const EMBEDDING_DIMENSION = 4096;
const EMBEDDING_BATCH_SIZE = 20;

const ADMIN_PASSWORD = process.env.ADMIN_PASSWORD ?? "";
const KEYS_FILE = join(
  import.meta.dirname ?? new URL(".", import.meta.url).pathname,
  "..",
  "keys.json"
);

// ── State ──────────────────────────────────────────────────────────────────

let allSections: Section[] = [];
let invertedIndex: Map<string, IndexEntry[]> = new Map();
let sectionEmbeddings: Float32Array | null = null;
let embeddingsReady = false;

// ── Key Management ──────────────────────────────────────────────────────────

function loadKeys(): KeyStore {
  try {
    if (existsSync(KEYS_FILE)) {
      return JSON.parse(readFileSync(KEYS_FILE, "utf-8"));
    }
  } catch (e) {
    console.error("Failed to load keys:", e);
  }
  return { keys: [] };
}

function saveKeys(store: KeyStore): void {
  writeFileSync(KEYS_FILE, JSON.stringify(store, null, 2));
}

function hashKey(key: string): string {
  return createHash("sha256").update(key).digest("hex");
}

function generateApiKey(): string {
  return "sk-" + randomUUID().replace(/-/g, "") + randomUUID().replace(/-/g, "");
}

// ── Source Hash ─────────────────────────────────────────────────────────────

function getMarkdownFiles(): string[] {
  return readdirSync(KNOWLEDGE_BASE_DIR)
    .filter((f) => f.endsWith(".md"))
    .sort((a, b) => parseInt(a, 10) - parseInt(b, 10));
}

function computeSourceHash(): string {
  const files = getMarkdownFiles();
  const parts: string[] = [];
  for (const f of files) {
    const stat = statSync(join(KNOWLEDGE_BASE_DIR, f));
    parts.push(`${f}:${stat.mtimeMs}`);
  }
  return createHash("sha256").update(parts.join(",")).digest("hex");
}

// ── Document Parser ────────────────────────────────────────────────────────

function isSectionStart(headingText: string): boolean {
  const h = headingText.trim();
  if (/^[a-z]{1,5}$/i.test(h) && !/[A-Z]{2,}/.test(h)) return false;
  if (/^LAMMPS Documentation,\s*Release/i.test(h)) return false;
  if (/^\d+$/.test(h)) return false;
  if (/^(Note|Warning|Contents|Install|Supporting info)\s*$/i.test(h)) return false;
  if (/^\$?\\?[ΘΘ]?\$?\s*Note$/i.test(h)) return false;
  if (/^\d+\.\d+\s+\S/.test(h)) return true;
  if (/^\d+\s+[A-Z]/.test(h)) return true;
  if (/^[IVX]+\s+[A-Z]/.test(h)) return true;
  if (/^[A-Z][A-Z\s]+$/.test(h) && h.length > 4) return true;
  if (/^LAMMPS Documentation$/i.test(h)) return true;
  if (/^About LAMMPS/i.test(h)) return true;
  return false;
}

function parseMarkdownFiles(): Section[] {
  const sections: Section[] = [];
  const files = getMarkdownFiles();

  for (const file of files) {
    const content = readFileSync(join(KNOWLEDGE_BASE_DIR, file), "utf-8");
    const lines = content.split("\n");
    let currentTitle = "";
    let currentContent: string[] = [];
    let currentLineStart = 1;

    const flush = () => {
      if (currentTitle && currentContent.length > 0) {
        const body = currentContent.join("\n").trim();
        if (body.length > 0) {
          sections.push({
            title: currentTitle,
            content: body,
            file,
            lineStart: currentLineStart,
            category: categorize(currentTitle, file),
          });
        }
      }
    };

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      if (line.startsWith("# ")) {
        const headingText = line.slice(2).trim();
        if (isSectionStart(headingText)) {
          flush();
          currentTitle = headingText;
          currentContent = [];
          currentLineStart = i + 1;
        } else {
          currentContent.push("", line);
        }
      } else {
        currentContent.push(line);
      }
    }
    flush();
  }
  return sections;
}

// ── Stub Merging ───────────────────────────────────────────────────────────

function isTocContent(content: string): boolean {
  const lines = content.split("\n").filter((l) => l.trim().length > 0);
  if (lines.length === 0) return true;
  let tocLines = 0;
  for (const line of lines) {
    if (/^\s*[\d.]+\s+.*\d+\s*$/.test(line) || /^\s*[\d.]+\s+.*\.\s*\.?\s*\d+\s*$/.test(line)) {
      tocLines++;
    }
  }
  return tocLines / lines.length > 0.5;
}

function mergeStubs(sections: Section[]): Section[] {
  // Phase 1: Remove pure TOC sections (mostly from 1.md)
  let result = sections.filter((s) => {
    if (s.file === "1.md" && isTocContent(s.content) && s.content.length < 2000) {
      return false;
    }
    return true;
  });

  // Phase 2: Merge stub sections (content < 500 chars) into next section in same file
  let i = 0;
  while (i < result.length) {
    const section = result[i];
    if (section.content.length < 500 && i + 1 < result.length) {
      const next = result[i + 1];
      if (next.file === section.file && next.content.length > section.content.length) {
        next.content = `## ${section.title}\n\n${section.content}\n\n---\n\n${next.content}`;
        result.splice(i, 1);
        continue;
      }
    }
    i++;
  }

  return result;
}

// ── Categorization ─────────────────────────────────────────────────────────

function categorize(title: string, file: string): string {
  const t = title.toLowerCase();
  const fileNum = parseInt(file, 10);

  // File-number + section-number based categorization
  if (fileNum >= 8 && fileNum <= 10) {
    if (/\bfix\b/.test(t)) return "fix";
    if (/\bpair[_ ]style/.test(t)) return "pair_style";
    if (/\bcompute\b/.test(t)) return "compute";
    if (/\bdump\b/.test(t)) return "dump";
    if (/\bkspace_style/.test(t)) return "kspace_style";
    return "command";
  }
  if (fileNum >= 11 && fileNum <= 14) {
    if (/\bcompute\b/.test(t) && !/\bfix\b/.test(t)) return "compute";
    return "fix";
  }
  if (fileNum === 15 || (fileNum === 16 && /^3\./.test(t))) {
    return "compute";
  }
  if ((fileNum === 16 && !/^3\./.test(t)) || fileNum === 17 || fileNum === 18) {
    return "pair_style";
  }
  if (fileNum === 19) {
    if (/\bbond/.test(t)) return "bond_style";
    if (/\bangle/.test(t)) return "angle_style";
    if (/\bdihedral/.test(t)) return "dihedral_style";
    if (/\bimproper/.test(t)) return "improper_style";
    if (/^5\./.test(t)) return "bond_style";
    return "general";
  }
  if (fileNum === 20) {
    if (/\bdump\b/.test(t)) return "dump";
    if (/\bthermo\b/.test(t)) return "thermo";
    return "command";
  }

  // Fallback: title-based (for files 1-7 and edge cases)
  if (/\bfix\s+\S/.test(t) && /command/.test(t)) return "fix";
  if (/\bpair_style\s+\S/.test(t) || /\bpair_coeff/.test(t)) return "pair_style";
  if (/\bcompute\s+\S/.test(t) && /command/.test(t)) return "compute";
  if (/\bbond_style\s+\S/.test(t) || /\bbond_coeff/.test(t)) return "bond_style";
  if (/\bangle_style\s+\S/.test(t) || /\bangle_coeff/.test(t)) return "angle_style";
  if (/\bdihedral_style\s+\S/.test(t)) return "dihedral_style";
  if (/\bimproper_style\s+\S/.test(t)) return "improper_style";
  if (/\bkspace_style\s+\S/.test(t)) return "kspace_style";
  if (/\bdump\b/.test(t) && /command/.test(t)) return "dump";
  if (/\bthermo\b/.test(t)) return "thermo";
  if (/\bfix\b/.test(t)) return "fix";
  if (/\bpair[_ ]style/.test(t)) return "pair_style";
  if (/\bcompute\b/.test(t)) return "compute";
  if (/\bcommand/.test(t)) return "command";
  if (/\binstall\b|\bbuild\b|\bcmake\b|\bmake\b/.test(t)) return "build";
  if (/\bpackage\b/.test(t)) return "package";
  if (/\berror\b|\bwarning\b/.test(t)) return "error";
  if (/\bintro|\boverview|\babout/.test(t)) return "introduction";
  return "general";
}

// ── Keyword Search Engine ──────────────────────────────────────────────────

function tokenize(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9_/\-\.]+/g, " ")
    .split(/\s+/)
    .filter((w) => w.length > 1);
}

function buildIndex(sections: Section[]): void {
  allSections = sections;
  invertedIndex = new Map();
  for (let i = 0; i < sections.length; i++) {
    const s = sections[i];
    for (const token of new Set(tokenize(s.title))) {
      if (!invertedIndex.has(token)) invertedIndex.set(token, []);
      invertedIndex.get(token)!.push({ sectionIdx: i, inTitle: true });
    }
    for (const token of new Set(tokenize(s.content))) {
      if (!invertedIndex.has(token)) invertedIndex.set(token, []);
      invertedIndex.get(token)!.push({ sectionIdx: i, inTitle: false });
    }
  }
}

function keywordSearch(query: string, maxResults: number): SearchResult[] {
  const queryTokens = tokenize(query);
  if (queryTokens.length === 0) return [];

  const scores = new Map<number, number>();
  for (const token of queryTokens) {
    const entries = invertedIndex.get(token);
    if (!entries) continue;
    for (const entry of entries) {
      const current = scores.get(entry.sectionIdx) || 0;
      scores.set(entry.sectionIdx, current + (entry.inTitle ? 10 : 1));
    }
  }

  const queryLower = query.toLowerCase();
  for (let i = 0; i < allSections.length; i++) {
    if (allSections[i].title.toLowerCase().includes(queryLower)) {
      scores.set(i, (scores.get(i) || 0) + 100);
    }
  }
  for (let i = 0; i < allSections.length; i++) {
    if (!scores.has(i)) continue;
    if (allSections[i].content.toLowerCase().includes(queryLower)) {
      scores.set(i, (scores.get(i) || 0) + 20);
    }
  }
  for (const [idx, score] of scores) {
    if (/command\b/.test(allSections[idx].title.toLowerCase())) {
      scores.set(idx, score + 5);
    }
  }
  for (const [idx, score] of scores) {
    if (/bibliography|index|table of contents/i.test(allSections[idx].title.toLowerCase())) {
      scores.set(idx, Math.floor(score * 0.3));
    }
  }

  return Array.from(scores.entries())
    .sort((a, b) => b[1] - a[1])
    .slice(0, maxResults)
    .map(([idx, score]) => ({
      title: allSections[idx].title,
      file: allSections[idx].file,
      category: allSections[idx].category,
      score,
      snippet: extractSnippet(allSections[idx].content, queryLower),
    }));
}

function extractSnippet(content: string, query: string): string {
  const pos = content.toLowerCase().indexOf(query);
  if (pos >= 0) {
    const start = Math.max(0, pos - 200);
    const end = Math.min(content.length, pos + query.length + 200);
    let snippet = content.slice(start, end).trim();
    if (start > 0) snippet = "..." + snippet;
    if (end < content.length) snippet += "...";
    return snippet;
  }
  const snippet = content.slice(0, 400).trim();
  return snippet.length < content.length ? snippet + "..." : snippet;
}

// ── Embedding / Vector Search ──────────────────────────────────────────────

async function callEmbeddingAPI(texts: string[]): Promise<number[][]> {
  const results: number[][] = [];

  for (let i = 0; i < texts.length; i += EMBEDDING_BATCH_SIZE) {
    const batch = texts.slice(i, i + EMBEDDING_BATCH_SIZE);
    const response = await fetch(EMBEDDING_API_URL, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${EMBEDDING_API_KEY}`,
      },
      body: JSON.stringify({
        model: EMBEDDING_MODEL,
        input: batch,
      }),
    });

    if (!response.ok) {
      const body = await response.text().catch(() => "");
      throw new Error(`Embedding API error: ${response.status} ${response.statusText} - ${body}`);
    }

    const data = (await response.json()) as { data: { embedding: number[] }[] };
    for (const item of data.data) {
      results.push(item.embedding);
    }

    if (i + EMBEDDING_BATCH_SIZE < texts.length) {
      console.error(`  Embedding progress: ${Math.min(i + EMBEDDING_BATCH_SIZE, texts.length)}/${texts.length}`);
    }
  }

  return results;
}

async function generateAllEmbeddings(): Promise<void> {
  const texts = allSections.map((s) => {
    const combined = `${s.title}\n${s.content}`;
    return combined.slice(0, 2000);
  });

  console.error(`Generating embeddings for ${texts.length} sections...`);
  const embeddings = await callEmbeddingAPI(texts);

  sectionEmbeddings = new Float32Array(allSections.length * EMBEDDING_DIMENSION);
  for (let i = 0; i < embeddings.length; i++) {
    const vec = embeddings[i];
    for (let j = 0; j < EMBEDDING_DIMENSION; j++) {
      sectionEmbeddings[i * EMBEDDING_DIMENSION + j] = vec[j] ?? 0;
    }
  }
  embeddingsReady = true;
  console.error(`Embeddings generated: ${embeddings.length} vectors of ${EMBEDDING_DIMENSION} dimensions`);
}

async function getQueryEmbedding(query: string): Promise<Float32Array | null> {
  try {
    const results = await callEmbeddingAPI([query]);
    if (results.length === 0) return null;
    return new Float32Array(results[0]);
  } catch (e) {
    console.error("Failed to get query embedding:", e);
    return null;
  }
}

function cosineSimilarity(
  query: Float32Array,
  embeddings: Float32Array,
  sectionIdx: number,
  dim: number
): number {
  const offset = sectionIdx * dim;
  let dot = 0, normA = 0, normB = 0;
  for (let i = 0; i < dim; i++) {
    const a = query[i];
    const b = embeddings[offset + i];
    dot += a * b;
    normA += a * a;
    normB += b * b;
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom === 0 ? 0 : dot / denom;
}

async function vectorSearch(query: string, maxResults: number): Promise<SearchResult[]> {
  if (!sectionEmbeddings || !embeddingsReady) return [];

  const queryEmb = await getQueryEmbedding(query);
  if (!queryEmb) return [];

  const scores: { idx: number; score: number }[] = [];
  for (let i = 0; i < allSections.length; i++) {
    const sim = cosineSimilarity(queryEmb, sectionEmbeddings, i, EMBEDDING_DIMENSION);
    if (sim > 0) {
      scores.push({ idx: i, score: sim });
    }
  }

  scores.sort((a, b) => b.score - a.score);

  return scores.slice(0, maxResults).map(({ idx, score }) => ({
    title: allSections[idx].title,
    file: allSections[idx].file,
    category: allSections[idx].category,
    score,
    snippet: allSections[idx].content.slice(0, 400) +
      (allSections[idx].content.length > 400 ? "..." : ""),
  }));
}

// ── Hybrid Search ──────────────────────────────────────────────────────────

async function hybridSearch(query: string, maxResults: number): Promise<SearchResult[]> {
  const kwResults = keywordSearch(query, maxResults * 2);

  let vecResults: SearchResult[] = [];
  if (embeddingsReady && sectionEmbeddings) {
    try {
      vecResults = await vectorSearch(query, maxResults * 2);
    } catch (e) {
      console.error("Vector search failed, using keyword-only:", e);
    }
  }

  if (vecResults.length === 0) {
    return kwResults.slice(0, maxResults);
  }

  // Normalize keyword scores to [0, 1]
  const maxKw = Math.max(...kwResults.map((r) => r.score), 1);
  const kwMap = new Map<string, { result: SearchResult; norm: number }>();
  for (const r of kwResults) {
    kwMap.set(r.title, { result: r, norm: r.score / maxKw });
  }

  // Normalize vector scores to [0, 1]
  const maxVec = Math.max(...vecResults.map((r) => r.score), 0.001);
  const vecMap = new Map<string, { result: SearchResult; norm: number }>();
  for (const r of vecResults) {
    vecMap.set(r.title, { result: r, norm: r.score / maxVec });
  }

  // Combine: 0.4 * keyword + 0.6 * vector
  const combined = new Map<string, { result: SearchResult; finalScore: number }>();

  for (const [title, kw] of kwMap) {
    const vecScore = vecMap.get(title)?.norm ?? 0;
    combined.set(title, {
      result: kw.result,
      finalScore: 0.4 * kw.norm + 0.6 * vecScore,
    });
  }

  for (const [title, vec] of vecMap) {
    if (!combined.has(title)) {
      const kwScore = kwMap.get(title)?.norm ?? 0;
      combined.set(title, {
        result: vec.result,
        finalScore: 0.4 * kwScore + 0.6 * vec.norm,
      });
    }
  }

  return Array.from(combined.values())
    .sort((a, b) => b.finalScore - a.finalScore)
    .slice(0, maxResults)
    .map(({ result, finalScore }) => ({
      ...result,
      score: Math.round(finalScore * 1000) / 1000,
    }));
}

// ── Section Retrieval ──────────────────────────────────────────────────────

function getSection(title: string): Section | undefined {
  const titleLower = title.toLowerCase().trim();

  let found = allSections.find((s) => s.title.toLowerCase() === titleLower);
  if (!found) {
    found = allSections.find((s) => s.title.toLowerCase().includes(titleLower));
  }
  if (!found) {
    const words = titleLower.split(/\s+/);
    let bestMatch: Section | undefined;
    let bestScore = 0;
    for (const s of allSections) {
      const sLower = s.title.toLowerCase();
      let matched = 0;
      for (const w of words) {
        if (sLower.includes(w)) matched++;
      }
      if (matched > bestScore) {
        bestScore = matched;
        bestMatch = s;
      }
    }
    found = bestScore > 0 ? bestMatch : undefined;
  }

  return found;
}

// ── List Commands ──────────────────────────────────────────────────────────

function listCommands(category?: string): { name: string; category: string; file: string }[] {
  const commandCategories = new Set([
    "fix", "pair_style", "compute", "command", "bond_style",
    "angle_style", "dihedral_style", "improper_style", "kspace_style", "dump",
  ]);

  const commandPattern = /command$|^[\d.]+\s+\w/;
  let filtered = allSections.filter((s) => {
    if (/^(Note|Warning|Contents|Install|Supporting info)$/i.test(s.title.trim())) return false;
    // Filter out three-level sub-sections (x.y.z like "3.4.1 Syntax")
    if (/^\d+\.\d+\.\d+/.test(s.title)) return false;
    return commandPattern.test(s.title) || commandCategories.has(s.category);
  });

  if (category) {
    filtered = filtered.filter((s) => s.category === category.toLowerCase().trim());
  }

  const seen = new Set<string>();
  const results: { name: string; category: string; file: string }[] = [];
  for (const s of filtered) {
    const key = s.title.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    results.push({ name: s.title, category: s.category, file: s.file });
  }
  return results;
}

// ── Cache Management ───────────────────────────────────────────────────────

function loadCache(sourceHash: string): boolean {
  try {
    if (!existsSync(CACHE_DIR)) return false;

    const metaPath = join(CACHE_DIR, "meta.json");
    const sectionsPath = join(CACHE_DIR, "sections.json");
    const embeddingsPath = join(CACHE_DIR, "embeddings.bin");

    if (!existsSync(metaPath) || !existsSync(sectionsPath)) return false;

    const meta: EmbeddingMeta = JSON.parse(readFileSync(metaPath, "utf-8"));
    if (meta.sourceHash !== sourceHash) return false;

    // Load sections
    const cached = JSON.parse(readFileSync(sectionsPath, "utf-8"));
    allSections = cached.sections;
    buildIndex(allSections);

    // Load embeddings if available
    if (existsSync(embeddingsPath) && meta.sectionCount === allSections.length) {
      const buf = readFileSync(embeddingsPath);
      sectionEmbeddings = new Float32Array(
        buf.buffer, buf.byteOffset, buf.byteLength / 4
      );
      if (sectionEmbeddings.length === allSections.length * meta.dimension) {
        embeddingsReady = true;
        console.error(`Loaded embedding cache: ${allSections.length} vectors`);
      } else {
        sectionEmbeddings = null;
        console.error("Embedding cache dimension mismatch, will regenerate");
      }
    }

    console.error(`Loaded section cache: ${allSections.length} sections`);
    return true;
  } catch (e) {
    console.error("Cache load failed:", e);
    return false;
  }
}

function saveCache(sourceHash: string): void {
  try {
    mkdirSync(CACHE_DIR, { recursive: true });

    // Save sections
    writeFileSync(
      join(CACHE_DIR, "sections.json"),
      JSON.stringify({ sections: allSections })
    );

    // Save embeddings
    if (sectionEmbeddings && embeddingsReady) {
      writeFileSync(
        join(CACHE_DIR, "embeddings.bin"),
        Buffer.from(sectionEmbeddings.buffer, sectionEmbeddings.byteOffset, sectionEmbeddings.byteLength)
      );
    }

    // Save meta
    const meta: EmbeddingMeta = {
      version: 1,
      model: EMBEDDING_MODEL,
      dimension: EMBEDDING_DIMENSION,
      sourceHash,
      sectionCount: allSections.length,
    };
    writeFileSync(join(CACHE_DIR, "meta.json"), JSON.stringify(meta, null, 2));

    console.error("Cache saved successfully");
  } catch (e) {
    console.error("Cache save failed:", e);
  }
}

// ── Initialization ─────────────────────────────────────────────────────────

async function initialize(): Promise<void> {
  const sourceHash = computeSourceHash();

  if (loadCache(sourceHash)) {
    if (!embeddingsReady && EMBEDDING_API_URL && EMBEDDING_API_KEY) {
      try {
        await generateAllEmbeddings();
        saveCache(sourceHash);
      } catch (e) {
        console.error("Embedding generation failed, continuing without vector search:", e);
      }
    }
    return;
  }

  console.error("Building index from markdown files...");
  const raw = parseMarkdownFiles();
  console.error(`Parsed ${raw.length} raw sections`);

  const merged = mergeStubs(raw);
  console.error(`After stub merging: ${merged.length} sections (removed ${raw.length - merged.length} stubs)`);

  allSections = merged;
  buildIndex(merged);

  if (EMBEDDING_API_URL && EMBEDDING_API_KEY) {
    try {
      await generateAllEmbeddings();
    } catch (e) {
      console.error("Embedding generation failed, continuing without vector search:", e);
    }
  } else {
    console.error("Embedding API not configured, using keyword search only");
  }

  saveCache(sourceHash);
}

// ── MCP Server Factory ─────────────────────────────────────────────────────

function createMcpServer(): McpServer {
  const server = new McpServer({
    name: "lammps-docs",
    version: "2.0.0",
  });

  // Tool 1: search_lammps (hybrid search)
  server.tool(
    "search_lammps",
    "Search LAMMPS documentation using hybrid keyword + semantic search. Supports Chinese and English queries. Returns matching sections with titles, relevance scores, and content snippets.",
    {
      query: z.string().describe("Search keywords or natural language query (e.g. 'pair_style lj/cut', 'fix npt', '温度控制', 'how to set thermostat')"),
      max_results: z.number().optional().describe("Maximum number of results to return (default: 10)"),
    },
    async ({ query, max_results }) => {
      const results = await hybridSearch(query, max_results ?? 10);
      if (results.length === 0) {
        return { content: [{ type: "text" as const, text: `No results found for "${query}". Try different keywords.` }] };
      }
      const text = results
        .map((r, i) =>
          `### ${i + 1}. ${r.title}\n**File:** ${r.file} | **Category:** ${r.category} | **Score:** ${r.score}\n\n${r.snippet}\n`
        )
        .join("\n---\n\n");
      return { content: [{ type: "text" as const, text: `Found ${results.length} result(s) for "${query}":\n\n${text}` }] };
    }
  );

  // Tool 2: get_section
  server.tool(
    "get_section",
    "Get the full content of a specific LAMMPS documentation section by title. Supports fuzzy matching.",
    {
      title: z.string().describe("Section title to look up (e.g. 'fix npt command', 'pair_style lj/cut')"),
    },
    async ({ title }) => {
      const section = getSection(title);
      if (!section) {
        const suggestions = await hybridSearch(title, 5);
        const sugText = suggestions.length > 0
          ? "\n\nDid you mean:\n" + suggestions.map((s) => `- ${s.title} (${s.file})`).join("\n")
          : "";
        return { content: [{ type: "text" as const, text: `Section "${title}" not found.${sugText}` }] };
      }
      return {
        content: [{
          type: "text" as const,
          text: `# ${section.title}\n**Source:** ${section.file}:${section.lineStart} | **Category:** ${section.category}\n\n${section.content}`,
        }],
      };
    }
  );

  // Tool 3: list_commands
  server.tool(
    "list_commands",
    "List all available LAMMPS commands/styles. Optionally filter by category: fix, pair_style, compute, command, bond_style, angle_style, dihedral_style, improper_style, kspace_style, dump.",
    {
      category: z.string().optional().describe("Filter by category: fix, pair_style, compute, command, bond_style, angle_style, dihedral_style, improper_style, kspace_style, dump"),
    },
    async ({ category }) => {
      const commands = listCommands(category);
      if (commands.length === 0) {
        return { content: [{ type: "text" as const, text: category ? `No commands found in category "${category}".` : "No commands found." }] };
      }
      const grouped = new Map<string, string[]>();
      for (const cmd of commands) {
        if (!grouped.has(cmd.category)) grouped.set(cmd.category, []);
        grouped.get(cmd.category)!.push(cmd.name);
      }
      let text = `Found ${commands.length} command(s)`;
      if (category) text += ` in category "${category}"`;
      text += ":\n\n";
      for (const [cat, names] of grouped) {
        text += `## ${cat} (${names.length})\n`;
        text += names.map((n) => `- ${n}`).join("\n");
        text += "\n\n";
      }
      return { content: [{ type: "text" as const, text }] };
    }
  );

  return server;
}

// ── HTTP Mode (Streamable HTTP) ────────────────────────────────────────────

async function startHttpServer() {
  const app = express();

  app.set("trust proxy", true);
  app.use(express.json());

  // IP whitelist
  app.use((req: Request, res: Response, next: NextFunction) => {
    const clientIp = req.ip ?? req.socket.remoteAddress ?? "";
    const normalized = clientIp.replace(/^::ffff:/, "");
    if (!ALLOWED_IPS.includes(normalized)) {
      console.log(`Blocked request from ${clientIp} (${normalized})`);
      res.status(403).json({ error: "Forbidden: IP not allowed" });
      return;
    }
    next();
  });

  // CORS
  app.use((_req: Request, res: Response, next: NextFunction) => {
    res.setHeader("Access-Control-Allow-Origin", "*");
    res.setHeader("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS");
    res.setHeader("Access-Control-Allow-Headers", "Content-Type, Authorization, Mcp-Session-Id");
    res.setHeader("Access-Control-Expose-Headers", "Mcp-Session-Id");
    if (_req.method === "OPTIONS") {
      res.status(204).end();
      return;
    }
    next();
  });

  // API Key authentication
  const apiKeyAuth = (req: Request, res: Response, next: NextFunction) => {
    const authHeader = req.headers.authorization;
    if (!authHeader) {
      res.status(401).json({ error: "Missing Authorization header. Use: Authorization: Bearer <API_KEY>" });
      return;
    }
    const parts = authHeader.split(" ");
    if (parts.length !== 2 || parts[0] !== "Bearer") {
      res.status(401).json({ error: "Invalid Authorization format. Use: Authorization: Bearer <API_KEY>" });
      return;
    }
    const token = parts[1];

    // Legacy single API_KEY check
    if (token === API_KEY) {
      next();
      return;
    }

    // Check against key store
    const tokenHash = hashKey(token);
    const store = loadKeys();
    const matchedKey = store.keys.find(k => k.active && k.key_hash === tokenHash);
    if (matchedKey) {
      matchedKey.last_used = new Date().toISOString();
      saveKeys(store);
      next();
      return;
    }

    res.status(403).json({ error: "Invalid API key" });
  };

  // Admin password authentication
  const adminAuth = (req: Request, res: Response, next: NextFunction) => {
    if (!ADMIN_PASSWORD) {
      res.status(503).json({ error: "Admin API not configured" });
      return;
    }
    const authHeader = req.headers.authorization;
    if (!authHeader) {
      res.status(401).json({ error: "Missing Authorization header" });
      return;
    }
    const parts = authHeader.split(" ");
    if (parts.length !== 2 || parts[0] !== "Bearer" || parts[1] !== ADMIN_PASSWORD) {
      res.status(403).json({ error: "Invalid admin password" });
      return;
    }
    next();
  };

  // Health check
  app.get("/health", (_req: Request, res: Response) => {
    res.json({
      status: "ok",
      sections: allSections.length,
      files: new Set(allSections.map((s) => s.file)).size,
      embeddingsReady,
    });
  });

  // ── Key Management API ──────────────────────────────────────────────────

  // Create a new API key
  app.post("/api/keys", adminAuth, (req: Request, res: Response) => {
    const { name } = req.body;
    if (!name || typeof name !== "string") {
      res.status(400).json({ error: "Missing 'name' field" });
      return;
    }
    const rawKey = generateApiKey();
    const store = loadKeys();
    const entry: ApiKey = {
      id: randomUUID(),
      key_hash: hashKey(rawKey),
      prefix: rawKey.slice(0, 7) + "...",
      name,
      created_at: new Date().toISOString(),
      last_used: null,
      active: true,
    };
    store.keys.push(entry);
    saveKeys(store);
    res.json({
      id: entry.id,
      key: rawKey,
      prefix: entry.prefix,
      name: entry.name,
      created_at: entry.created_at,
    });
  });

  // List all API keys (no full key shown)
  app.get("/api/keys", adminAuth, (_req: Request, res: Response) => {
    const store = loadKeys();
    const keys = store.keys.map(k => ({
      id: k.id,
      prefix: k.prefix,
      name: k.name,
      created_at: k.created_at,
      last_used: k.last_used,
      active: k.active,
    }));
    res.json({ keys });
  });

  // Revoke an API key
  app.delete("/api/keys/:id", adminAuth, (req: Request, res: Response) => {
    const store = loadKeys();
    const key = store.keys.find(k => k.id === req.params.id);
    if (!key) {
      res.status(404).json({ error: "Key not found" });
      return;
    }
    key.active = false;
    saveKeys(store);
    res.json({ success: true });
  });

  // Session management
  const transports: Record<string, StreamableHTTPServerTransport> = {};

  // MCP endpoint — POST
  app.post("/mcp", apiKeyAuth, async (req: Request, res: Response) => {
    const sessionId = req.headers["mcp-session-id"] as string | undefined;

    try {
      let transport: StreamableHTTPServerTransport;

      if (sessionId && transports[sessionId]) {
        transport = transports[sessionId];
      } else if (!sessionId && isInitializeRequest(req.body)) {
        transport = new StreamableHTTPServerTransport({
          sessionIdGenerator: () => randomUUID(),
          onsessioninitialized: (sid) => {
            console.log(`Session initialized: ${sid}`);
            transports[sid] = transport;
          },
        });

        transport.onclose = () => {
          const sid = transport.sessionId;
          if (sid && transports[sid]) {
            console.log(`Session closed: ${sid}`);
            delete transports[sid];
          }
        };

        const server = createMcpServer();
        await server.connect(transport);
        await transport.handleRequest(req, res, req.body);
        return;
      } else {
        res.status(400).json({
          jsonrpc: "2.0",
          error: { code: -32000, message: "Bad Request: No valid session ID provided" },
          id: null,
        });
        return;
      }

      await transport.handleRequest(req, res, req.body);
    } catch (error) {
      console.error("Error handling POST /mcp:", error);
      if (!res.headersSent) {
        res.status(500).json({
          jsonrpc: "2.0",
          error: { code: -32603, message: "Internal server error" },
          id: null,
        });
      }
    }
  });

  // MCP endpoint — GET (SSE)
  app.get("/mcp", apiKeyAuth, async (req: Request, res: Response) => {
    const sessionId = req.headers["mcp-session-id"] as string | undefined;
    if (!sessionId || !transports[sessionId]) {
      res.status(400).json({ error: "Invalid or missing session ID" });
      return;
    }
    await transports[sessionId].handleRequest(req, res);
  });

  // MCP endpoint — DELETE
  app.delete("/mcp", apiKeyAuth, async (req: Request, res: Response) => {
    const sessionId = req.headers["mcp-session-id"] as string | undefined;
    if (!sessionId || !transports[sessionId]) {
      res.status(400).json({ error: "Invalid or missing session ID" });
      return;
    }
    await transports[sessionId].handleRequest(req, res);
  });

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`LAMMPS MCP Server (Streamable HTTP) listening on http://0.0.0.0:${PORT}/mcp`);
    console.log(`Health check: http://0.0.0.0:${PORT}/health`);
    console.log(`Indexed: ${allSections.length} sections from ${new Set(allSections.map((s) => s.file)).size} files`);
    console.log(`Embeddings: ${embeddingsReady ? "ready" : "not available"}`);
  });

  process.on("SIGINT", async () => {
    console.log("\nShutting down...");
    for (const sid of Object.keys(transports)) {
      await transports[sid].close().catch(() => {});
      delete transports[sid];
    }
    process.exit(0);
  });
}

// ── Stdio Mode ─────────────────────────────────────────────────────────────

async function startStdioServer() {
  const server = createMcpServer();
  const transport = new StdioServerTransport();
  await server.connect(transport);
  console.error(`LAMMPS MCP Server (stdio) started: ${allSections.length} sections indexed. Embeddings: ${embeddingsReady ? "ready" : "not available"}`);
}

// ── Main ───────────────────────────────────────────────────────────────────

await initialize();

const mode = process.argv.includes("--stdio") ? "stdio" : "http";

if (mode === "stdio") {
  startStdioServer().catch((err) => {
    console.error("Fatal error:", err);
    process.exit(1);
  });
} else {
  startHttpServer().catch((err) => {
    console.error("Fatal error:", err);
    process.exit(1);
  });
}
