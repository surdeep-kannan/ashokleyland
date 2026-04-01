const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('api', {
    selectVideoFile: () => ipcRenderer.invoke('SELECT_VIDEO_FILE'),
    startPipeline: (videoPath) => ipcRenderer.send('START_PIPELINE', videoPath),
    sendVerificationAnswer: (answer) => ipcRenderer.send('VERIFICATION_ANSWER', answer),
    onBackendUpdate: (callback) => {
        ipcRenderer.removeAllListeners('backend-update');
        ipcRenderer.on('backend-update', (event, data) => callback(data));
    },
    onBackendLog: (callback) => {
        ipcRenderer.removeAllListeners('backend-log');
        ipcRenderer.on('backend-log', (event, msg) => callback(msg));
    },
    onBackendComplete: (callback) => {
        ipcRenderer.removeAllListeners('backend-complete');
        ipcRenderer.on('backend-complete', (event, code) => callback(code));
    },
    removeAllListeners: () => {
        ipcRenderer.removeAllListeners('backend-update');
        ipcRenderer.removeAllListeners('backend-log');
        ipcRenderer.removeAllListeners('backend-complete');
    }
});
