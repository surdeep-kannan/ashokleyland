export { };

declare global {
    interface Window {
        api: {
            selectVideoFile: () => Promise<string | null>;
            startPipeline: (videoPath: string) => void;
            sendVerificationAnswer: (answer: string) => void;
            onBackendUpdate: (callback: (data: any) => void) => void;
            onBackendLog: (callback: (msg: string) => void) => void;
            onBackendComplete: (callback: (code: number) => void) => void;
            removeAllListeners: () => void;
        };
    }
}
