const { app, BrowserWindow, ipcMain, dialog } = require('electron');
const path = require('path');
const { spawn } = require('child_process');
const fs = require('fs');

// Disable GPU acceleration for CPU-only environments to prevent cache/disk errors
app.disableHardwareAcceleration();
app.commandLine.appendSwitch('disable-gpu');
app.commandLine.appendSwitch('disable-software-rasterizer');
app.commandLine.appendSwitch('disable-gpu-compositing');
app.commandLine.appendSwitch('disable-gpu-rasterization');
app.commandLine.appendSwitch('no-sandbox');

let mainWindow;
let pythonProcess = null;

function createWindow() {
    mainWindow = new BrowserWindow({
        width: 1400,
        height: 900,
        webPreferences: {
            preload: path.join(__dirname, 'preload.cjs'),
            contextIsolation: true,
            nodeIntegration: false,
            webSecurity: false
        }
    });

    // Remove menu bar to make it look clean and like an app
    mainWindow.setMenuBarVisibility(false);

    const isDev = process.env.NODE_ENV === 'development';

    if (isDev) {
        // Try both ports in case concurrently shifted one
        mainWindow.loadURL('http://localhost:5173').catch(() => {
            mainWindow.loadURL('http://localhost:5174');
        });
        mainWindow.webContents.openDevTools();
    } else {
        mainWindow.loadFile(path.join(__dirname, 'dist', 'index.html'));
    }
}

app.whenReady().then(createWindow);

app.on('window-all-closed', () => {
    if (process.platform !== 'darwin') {
        app.quit();
    }
    if (pythonProcess) {
        pythonProcess.kill();
    }
});

ipcMain.on('START_PIPELINE', (event, videoPath) => {
    console.log('Starting AI Pipeline for:', videoPath);

    const pythonExecutable = path.resolve(__dirname, '..', 'gen', 'venv', 'Scripts', 'python.exe');
    const scriptPath = path.resolve(__dirname, '..', 'gen', 'interactive_process.py');

    // Launch via virtualenv python so dependencies work correctly
    pythonProcess = spawn(pythonExecutable, [scriptPath, '--video', videoPath]);

    pythonProcess.stdout.on('data', (data) => {
        try {
            const rawString = data.toString().trim();
            const msgs = rawString.split('\n');
            msgs.forEach(msg => {
                if (!msg) return;
                try {
                    const parsed = JSON.parse(msg);
                    mainWindow.webContents.send('backend-update', parsed);
                } catch (e) {
                    mainWindow.webContents.send('backend-log', msg);
                }
            });
        } catch (err) {
            console.error(err);
        }
    });

    pythonProcess.stderr.on('data', (data) => {
        console.log('PYTHON ERROR:', data.toString());
        mainWindow.webContents.send('backend-log', "ERROR: " + data.toString());
    });

    pythonProcess.on('close', (code) => {
        mainWindow.webContents.send('backend-complete', code);
    });
});

ipcMain.handle('SELECT_VIDEO_FILE', async () => {
    const result = await dialog.showOpenDialog(mainWindow, {
        properties: ['openFile'],
        filters: [{ name: 'Videos', extensions: ['mp4', 'mkv', 'avi'] }]
    });
    if (!result.canceled && result.filePaths.length > 0) {
        return result.filePaths[0]; // Absolute OS path
    }
    return null;
});

ipcMain.on('VERIFICATION_ANSWER', (event, answer) => {
    console.log('User provided answer:', answer);
    if (pythonProcess) {
        pythonProcess.stdin.write(JSON.stringify({ type: 'VERIFICATION_ANSWER', answer }) + '\n');
    }
});
