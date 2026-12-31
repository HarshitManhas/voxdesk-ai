// Download and verify the two whisper.cpp weights during the Vercel build.
import {createHash} from 'node:crypto'
import {writeFile} from 'node:fs/promises'
const weights = [
  ['tiny', 'ggerganov/whisper.cpp/resolve/main/ggml-tiny.en-q5_1.bin', 'c77c5766f1cef09b6b7d47f21b546cbddd4157886b3b5d6d4f709e91e66c7c2b'],
  ['silero', 'ggml-org/whisper-vad/resolve/main/ggml-silero-v5.1.2.bin', '29940d98d42b91fbd05ce489f3ecf7c72f0a42f027e4875919a28fb4c04ea2cf']
]
for (const [name,path,digest] of weights) {
  const response = await fetch('https://huggingface.co/'+path)
  if (!response.ok) throw Error('Download failed for '+name+' '+response.status)
  const data = Buffer.from(await response.arrayBuffer())
  if (createHash('sha256').update(data).digest('hex') !== digest) throw Error('Bad checksum for '+name)
  await writeFile('models/'+name+'.bin', data)
}
