/**
 * backend-server.cjs
 * Express backend that:
 *  - POST /start      -> spawns Python pipeline for a given video path
 *  - GET  /events     -> SSE stream of PROGRESS / LOW_CONFIDENCE events
 *  - POST /verify     -> sends verification answer back to Python stdin
 *  - GET  /status     -> quick health check
 */

const express = require('express');
const cors = require('cors');
const path = require('path');
const { spawn } = require('child_process');

const app = express();
const PORT = 3001;

app.use(cors());
app.use(express.json());

let pythonProcess = null;
let sseClients = [];  // connected EventSource clients
let lastEvent = null; // cache last event for late joiners

// ── Broadcast to all SSE clients ─────────────────────────────────────────────
function broadcast(data) {
    const payload = `data: ${JSON.stringify(data)}\n\n`;
    lastEvent = data;
    sseClients.forEach(res => {
        try { res.write(payload); } catch (_) { }
    });
    // Always print to Node terminal too — easy log viewing
    const tag = data.type === 'LOG' ? '  LOG' : data.type === 'PROGRESS' ? ' PROG' : ' DATA';
    const msg = data.msg || data.stage || JSON.stringify(data);
    console.log(`[${tag}] ${msg}`);
}

// ── Health check ─────────────────────────────────────────────────────────────
app.get('/status', (_req, res) => {
    res.json({ running: !!pythonProcess, port: PORT });
});

// ── SSE stream ───────────────────────────────────────────────────────────────
app.get('/events', (req, res) => {
    res.setHeader('Content-Type', 'text/event-stream');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Connection', 'keep-alive');
    res.flushHeaders();

    // Send last known event to late joiners
    if (lastEvent) res.write(`data: ${JSON.stringify(lastEvent)}\n\n`);

    sseClients.push(res);
    console.log(`[SSE] Client connected. Total: ${sseClients.length}`);

    req.on('close', () => {
        sseClients = sseClients.filter(c => c !== res);
        console.log(`[SSE] Client disconnected. Total: ${sseClients.length}`);
    });
});

// ── Start pipeline ───────────────────────────────────────────────────────────
app.post('/start', (req, res) => {
    const { videoPath } = req.body;
    if (!videoPath) return res.status(400).json({ error: 'videoPath required' });

    // Kill any existing process
    if (pythonProcess) {
        pythonProcess.kill();
        pythonProcess = null;
    }

    const pythonExe = path.resolve(__dirname, '..', '..', 'gen', 'venv', 'Scripts', 'python.exe');
    const pythonDir = path.resolve('D:\\ashok\\ashokley');
    const scriptPath = path.resolve(pythonDir, 'cli_entry.py');

    console.log(`\n${'='.repeat(60)}`);
    console.log(`[START] Launching Python pipeline`);
    console.log(`        Script : ${scriptPath}`);
    console.log(`        Video  : ${videoPath}`);
    console.log(`        Python : ${pythonExe}`);
    console.log(`${'='.repeat(60)}\n`);
    const pythonProcessArgs = ['-u', scriptPath, '--video', videoPath];
    if (req.body.context) {
        pythonProcessArgs.push('--context', req.body.context);
    }

    pythonProcess = spawn(pythonExe, pythonProcessArgs, { cwd: pythonDir });

    pythonProcess.stdout.on('data', (chunk) => {
        const lines = chunk.toString().split('\n').filter(l => l.trim());
        lines.forEach(line => {
            try {
                const parsed = JSON.parse(line);
                broadcast(parsed);
            } catch (_) {
                broadcast({ type: 'LOG', msg: line });
            }
        });
    });

    pythonProcess.stderr.on('data', (chunk) => {
        const msg = chunk.toString().trim();
        if (msg) {
            console.error(`[PY-STDERR] ${msg}`);
            // Do not broadcast as ERROR: to the frontend unless it is an explicit exception, 
            // because libraries like HuggingFace output warnings/infos to stderr natively.
            if (msg.toLowerCase().includes('traceback') || msg.toLowerCase().includes('error:')) {
                broadcast({ type: 'LOG', msg: `PY-ERR: ${msg}` });
            }
        }
    });

    pythonProcess.on('close', (code) => {
        console.log(`\n[DONE] Python exited with code ${code}`);
        broadcast({ type: 'COMPLETE', code });
        pythonProcess = null;
    });

    res.json({ started: true, videoPath });
});

// ── Send verification answer ─────────────────────────────────────────────────
app.post('/verify', (req, res) => {
    const { answer } = req.body;
    if (!pythonProcess) return res.status(400).json({ error: 'No pipeline running' });
    if (!answer) return res.status(400).json({ error: 'answer required' });

    const payload = JSON.stringify({ type: 'VERIFICATION_ANSWER', answer }) + '\n';
    if (pythonProcess) pythonProcess.stdin.write(payload);
    console.log(`[VERIFY] Sent answer: ${answer}`);
    res.json({ sent: true, answer });
});

// ── Pause / Resume ───────────────────────────────────────────────────────────
app.post('/pause', (req, res) => {
    if (pythonProcess) {
        pythonProcess.stdin.write(JSON.stringify({ type: 'PAUSE' }) + '\n');
        console.log('[CONTROL] Sent PAUSE signal');
    }
    res.json({ status: 'paused' });
});

app.post('/resume', (req, res) => {
    if (pythonProcess) {
        pythonProcess.stdin.write(JSON.stringify({ type: 'RESUME' }) + '\n');
        console.log('[CONTROL] Sent RESUME signal');
    }
    res.json({ status: 'resumed' });
});

app.post('/stop', (req, res) => {
    if (pythonProcess) {
        pythonProcess.kill('SIGINT');
        pythonProcess = null;
        console.log('[CONTROL] Process STOPPED by user');
    }
    res.json({ status: 'stopped' });
});

app.get('/sop', (_req, res) => {
    const fs = require('fs');
    const finalPath = "d:\\ashok\\gen\\sop.txt";
    if (fs.existsSync(finalPath)) {
        res.sendFile(finalPath);
    } else {
        res.status(404).json({ error: 'SOP not found yet' });
    }
});

app.get('/sop-log', (_req, res) => {
    const fs = require('fs');
    const reportPath = "d:\\ashok\\gen\\chunk_00_report.txt";
    if (fs.existsSync(reportPath)) {
        const raw = fs.readFileSync(reportPath, 'utf8');
        const lines = raw.split('\n').filter(l => l.trim());
        const parsed = lines.map(line => {
            const m = line.match(/Time (\d+:\d+:\d+):\s*(.*)/);
            if (m) {
                const ts = m[1];
                const rest = m[2];
                const action = rest.includes('|') ? rest.split('|')[0].replace('ACTION:', '').trim() : rest.replace('ACTION:', '').trim();
                return { Timestamp: ts, Action: action };
            }
            return null;
        }).filter(Boolean);
        res.json(parsed);
    } else {
        res.status(404).json({ error: 'Log not found' });
    }
});

// ── Start server ─────────────────────────────────────────────────────────────
app.listen(PORT, () => {
    console.log(`\n  SOP System Backend`);
    console.log(`  Running on http://localhost:${PORT}`);
    console.log(`  Endpoints:`);
    console.log(`    GET  /status    -> health check`);
    console.log(`    GET  /events    -> SSE log stream`);
    console.log(`    POST /start     -> { videoPath }`);
    console.log(`    POST /verify    -> { answer }\n`);
});
