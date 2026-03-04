const recordBtn = document.getElementById('recordBtn');
const stopBtn = document.getElementById('stopBtn');
const statusText = document.getElementById('statusText');
const transcription = document.getElementById('transcription');

let mediaRecorder = null;
let audioChunks = [];

function setStatus(message) {
  statusText.textContent = `Status: ${message}`;
}

function floatTo16BitPCM(float32Array) {
  const buffer = new ArrayBuffer(float32Array.length * 2);
  const view = new DataView(buffer);
  let offset = 0;

  for (let i = 0; i < float32Array.length; i += 1) {
    const sample = Math.max(-1, Math.min(1, float32Array[i]));
    view.setInt16(offset, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
    offset += 2;
  }

  return buffer;
}

function createWavBlob(samples, sampleRate) {
  const pcmBuffer = floatTo16BitPCM(samples);
  const wavBuffer = new ArrayBuffer(44 + pcmBuffer.byteLength);
  const view = new DataView(wavBuffer);

  function writeString(offset, str) {
    for (let i = 0; i < str.length; i += 1) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  }

  writeString(0, 'RIFF');
  view.setUint32(4, 36 + pcmBuffer.byteLength, true);
  writeString(8, 'WAVE');
  writeString(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(36, 'data');
  view.setUint32(40, pcmBuffer.byteLength, true);

  new Uint8Array(wavBuffer, 44).set(new Uint8Array(pcmBuffer));
  return new Blob([wavBuffer], { type: 'audio/wav' });
}

async function convertBlobToWav(blob) {
  const arrayBuffer = await blob.arrayBuffer();
  const audioContext = new AudioContext();

  try {
    const audioBuffer = await audioContext.decodeAudioData(arrayBuffer.slice(0));
    const channelData = audioBuffer.getChannelData(0);
    return createWavBlob(channelData, audioBuffer.sampleRate);
  } finally {
    await audioContext.close();
  }
}

async function sendForTranscription(blob) {
  setStatus('Transcribing...');
  const wavBlob = await convertBlobToWav(blob);

  const formData = new FormData();
  formData.append('audio', wavBlob, 'recording.wav');

  const response = await fetch('/transcribe', {
    method: 'POST',
    body: formData,
  });

  const payload = await response.json();

  if (!response.ok) {
    throw new Error(payload.error || 'Transcription failed');
  }

  transcription.value = payload.transcription || '';
  setStatus('Done');
}

recordBtn.addEventListener('click', async () => {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    mediaRecorder = new MediaRecorder(stream);
    audioChunks = [];

    mediaRecorder.ondataavailable = (event) => {
      if (event.data && event.data.size > 0) {
        audioChunks.push(event.data);
      }
    };

    mediaRecorder.onstop = async () => {
      try {
        const blob = new Blob(audioChunks, { type: mediaRecorder.mimeType || 'audio/webm' });
        await sendForTranscription(blob);
      } catch (error) {
        setStatus(`Error: ${error.message}`);
      }
    };

    mediaRecorder.start();
    setStatus('Recording...');
    recordBtn.disabled = true;
    stopBtn.disabled = false;
  } catch (error) {
    setStatus(`Microphone error: ${error.message}`);
  }
});

stopBtn.addEventListener('click', () => {
  if (mediaRecorder && mediaRecorder.state !== 'inactive') {
    mediaRecorder.stop();
    mediaRecorder.stream.getTracks().forEach((track) => track.stop());
  }

  recordBtn.disabled = false;
  stopBtn.disabled = true;
});
