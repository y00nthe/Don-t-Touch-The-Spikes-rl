import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { gzipSync } from "node:zlib";

import { BIRD_GRAVITY, BIRD_JUMP_STRENGTH, HEIGHT, WALL_MARGIN, WIDTH } from "../src/config";
import { GamePanel, SPIKE_SLOTS } from "../src/gamepanel";
import { intersects, Rect } from "../src/gameobject";
import { SPIKE_HEIGHT } from "../src/spike";
import { MemoryStorage } from "../src/storage";
import { seededRng } from "../tests/rng";

const LEVEL = 2;
const DT = 1 / 60;
const RNG_HEAD = 16;

interface TraceSpec {
  seed: number;
  policy: "random" | "oracle";
  p: number;
  maxSteps: number;
}

const SPECS: TraceSpec[] = [
  { seed: 1, policy: "random", p: 0.08, maxSteps: 3000 },
  { seed: 7, policy: "random", p: 0.08, maxSteps: 3000 },
  { seed: 42, policy: "random", p: 0.12, maxSteps: 3000 },
  { seed: 2024, policy: "random", p: 0.05, maxSteps: 3000 },
  { seed: 3, policy: "random", p: 0.0, maxSteps: 3000 },
  { seed: 1, policy: "oracle", p: 0.001, maxSteps: 4000 },
  { seed: 42, policy: "oracle", p: 0.001, maxSteps: 4000 },
  { seed: 31337, policy: "oracle", p: 0.002, maxSteps: 4000 },
  { seed: 0, policy: "oracle", p: 0.0, maxSteps: 4000 },
];

const COLUMNS = [
  "bird.x", "bird.y", "bird.vx", "bird.vy", "bird.facingRight",
  "score", "highScore", "coins", "gameOver", "started",
  "waitingForSpikes", "spikeDelayTimer",
  "coin.x", "coin.y", "coin.totalTime",
] as const;

type Row = (number | boolean | null)[];

function stateRow(g: GamePanel): Row {
  const b = g.getBird();
  const c = g.getCurrentCoin();
  const timer = (g as unknown as { spikeDelayTimer: number }).spikeDelayTimer;
  return [
    b.getX(), b.getY(), b.getVelocityX(), b.getVelocityY(), b.isFacingRight(),
    g.getScore(), g.getHighScore(), g.getCoins(), g.isGameOver(), g.isStarted(),
    g.isWaitingForSpikes(), timer,
    c ? c.getX() : null, c ? c.getY() : null, c ? c.getTotalTime() : null,
  ];
}

function spikesOf(g: GamePanel): { left: number[]; right: number[] } {
  return {
    left: g.getSpikesLeft().map((s) => s.getY()),
    right: g.getSpikesRight().map((s) => s.getY()),
  };
}

function planMargin(g: GamePanel, jumpAt: number | null): number {
  const bird = g.getBird();
  const w = bird.getWidth();
  const h = bird.getHeight();
  const vx = bird.getVelocityX();
  let x = bird.getX();
  let y = bird.getY();
  let vy = bird.getVelocityY();
  const hitboxes: Rect[] = [...g.getSpikesLeft(), ...g.getSpikesRight()].map((s) => s.getHitbox());
  let margin = Infinity;

  for (let k = 0; k < 400; k++) {
    if (k === jumpAt) vy = BIRD_JUMP_STRENGTH;
    x += vx * DT;
    y += vy * DT;
    vy += BIRD_GRAVITY * DT;
    const box: Rect = { x, y, width: w, height: h };
    if (y < WALL_MARGIN || y + h > HEIGHT - WALL_MARGIN) return -Infinity;
    margin = Math.min(margin, y - WALL_MARGIN, HEIGHT - WALL_MARGIN - (y + h));
    for (const hb of hitboxes) {
      if (intersects(box, hb)) return -Infinity;
      if (x < hb.x + hb.width && hb.x < x + w) {
        margin = Math.min(margin, Math.max(hb.y - (y + h), y - (hb.y + hb.height)));
      }
    }
    if (x <= 0 || x + w >= WIDTH) break;
  }
  return margin;
}

function oracleAction(g: GamePanel): 0 | 1 {
  let best = -Infinity;
  let bestJumpNow = false;
  const plans: (number | null)[] = [null];
  for (let j = 0; j < 120; j++) plans.push(j);
  for (const j of plans) {
    const m = planMargin(g, j);
    if (m > best) {
      best = m;
      bestJumpNow = j === 0;
    }
  }
  if (best > -Infinity) return bestJumpNow ? 1 : 0;

  const bird = g.getBird();
  const wall = bird.getVelocityX() > 0 ? g.getSpikesRight() : g.getSpikesLeft();
  const occupied = new Set(wall.map((s) => Math.round((s.getY() - WALL_MARGIN) / SPIKE_HEIGHT)));
  let run = { start: 0, len: 0 };
  let start = -1;
  for (let i = 0; i <= SPIKE_SLOTS; i++) {
    const free = i < SPIKE_SLOTS && !occupied.has(i);
    if (free && start < 0) start = i;
    if (!free && start >= 0) {
      if (i - start > run.len) run = { start, len: i - start };
      start = -1;
    }
  }
  const targetY = WALL_MARGIN + (run.start + run.len / 2) * SPIKE_HEIGHT - bird.getHeight() / 2;
  return bird.getY() > targetY && bird.getVelocityY() > 0 ? 1 : 0;
}

function generate(spec: TraceSpec) {
  const head = seededRng(spec.seed);
  const rngHead = Array.from({ length: RNG_HEAD }, () => head());

  const g = new GamePanel(LEVEL, { rng: seededRng(spec.seed), storage: new MemoryStorage() });
  g.start();
  const actionRng = seededRng((spec.seed * 2654435761 + 12345) >>> 0);

  const rows: Row[] = [stateRow(g)];
  const actions: number[] = [];
  const events: number[][] = [];
  const spikes: { step: number; left: number[]; right: number[] }[] = [{ step: 0, ...spikesOf(g) }];
  let lastSpikes = JSON.stringify(spikesOf(g));

  for (let t = 1; t <= spec.maxSteps; t++) {
    let a: 0 | 1;
    if (spec.policy === "random") {
      a = actionRng() < spec.p ? 1 : 0;
    } else {
      a = oracleAction(g);
      if (actionRng() < spec.p) a = a === 1 ? 0 : 1;
    }
    if (a === 1) g.jump();
    const ev = g.update(DT);

    actions.push(a);
    events.push([Number(ev.bounced), Number(ev.coinCollected), Number(ev.died)]);
    rows.push(stateRow(g));
    const sp = spikesOf(g);
    const key = JSON.stringify(sp);
    if (key !== lastSpikes) {
      spikes.push({ step: t, ...sp });
      lastSpikes = key;
    }
    if (ev.died) break;
  }

  return { ...spec, level: LEVEL, dt: DT, rngHead, actions, events, rows, spikes };
}

const traces = SPECS.map(generate);
const out = resolve(dirname(fileURLToPath(import.meta.url)), "../rl/tests/fixtures/parity_traces.json.gz");
mkdirSync(dirname(out), { recursive: true });
writeFileSync(out, gzipSync(JSON.stringify({ columns: COLUMNS, traces })));

for (const t of traces) {
  const last = t.rows[t.rows.length - 1];
  console.log(
    `seed=${t.seed} policy=${t.policy} steps=${t.actions.length} score=${last[5]} coins=${last[7]} died=${last[8]}`,
  );
}
console.log(`-> ${out}`);
