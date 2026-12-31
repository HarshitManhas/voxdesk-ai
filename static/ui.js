const $ = id => document.getElementById(id)
const synth = window.speechSynthesis
const session = crypto.randomUUID()
const turns = []
const sample = new Audio('sample.wav')
let busy = false, recorder, stopTimer, analyzer, audioContext

async function request(endpoint, value) {
  const form = value instanceof FormData
  const response = await fetch('/api/' + endpoint, {
    method: 'POST',
    headers: form ? {} : {'Content-Type':'application/json'},
    body: form ? value : JSON.stringify(value)
  })
  if (!response.ok) {
    const data = await response.json().catch(() => ({}))
    throw Error(typeof data.detail === 'string' ? data.detail : 'Request failed. Please try again.')
  }
  return response.json()
}

function status(text = '') {
  busy = Boolean(text)
  $('state').textContent = text || 'Ready to listen'
  $('micLabel').textContent = recorder ? 'Stop recording' : 'Start speaking'
  $('mic').disabled = busy && !recorder
  document.querySelectorAll('#sample, #send, #suggestions button, .orders button').forEach(b => b.disabled = busy)
  $('submitID').disabled = busy || code.length !== 4
}

function bubble(text, user = false) {
  const el = document.createElement('div')
  el.className = user ? 'message mine' : 'message'
  const name = document.createElement('small')
  name.textContent = user ? 'You' : 'VoxDesk'
  const content = document.createElement('div')
  content.textContent = text
  el.append(name, content)
  $('chat').append(el)
  $('chat').scrollTop = $('chat').scrollHeight
}

function suggestions(step) {
  const options = {
    'Ready': ['Track my order', 'Reschedule delivery'],
    'Confirm change': ['Yes', 'No'],
    'Need day': ['Tomorrow', 'Friday', 'Cancel'],
    'Need order ID': ['4821', '7352', 'Cancel']
  }
  $('suggestions').replaceChildren()
  for (const text of options[step] || []) {
    const btn = document.createElement('button')
    btn.textContent = text
    btn.onclick = () => send(text)
    $('suggestions').append(btn)
  }
}

async function send(message) {
  if (!message.trim()) return false
  synth?.cancel()
  $('error').textContent = ''
  status('Checking order…')
  try {
    if (turns.length >= 100) throw Error('Session complete. Reset the demo to start again.')
    const result = await request('chat', {session, message, history: turns})
    turns.push(message)
    bubble(message, true)
    bubble(result.text)
    $('intent').textContent = result.intent[0].toUpperCase() + result.intent.slice(1)
    $('order').textContent = result.order ? '#' + result.order : '—'
    $('step').textContent = result.step
    suggestions(result.step)
    if (synth && $('voice').checked) {
      const speech = new SpeechSynthesisUtterance(result.text.replace(/\d{4}/g, n => n.split('').join(' ')))
      speech.lang = 'en-IN'
      synth.speak(speech)
    }
    return true
  } catch (error) {
    $('error').textContent = error.message
    return false
  } finally {
    status()
  }
}

$('reset').onclick = () => { synth?.cancel(); location.reload() }
$('voice').onchange = () => synth?.cancel()
document.querySelectorAll('[data-id]').forEach(button => button.onclick = () => send(button.dataset.id))
document.querySelector('form').onsubmit = async event => {
  event.preventDefault()
  if (busy) return
  const value = $('msg').value
  if (await send(value) && value === $('msg').value) $('msg').value = ''
}
bubble('Hi! I can track a package or reschedule a delivery. What can I help you with?')
suggestions('Ready')

// A live amplitude display during recording, a static illustration when idle.
const wave = $('wave').getContext('2d')
const gradient = wave.createLinearGradient(0,0,1260,0)
;['#388189', '#71f1cc', '#bffff6', '#82ceff', '#477492'].forEach((c,i) => gradient.addColorStop(i/4,c))
function drawWave(levels) {
  wave.clearRect(0,0,1260,180)
  wave.fillStyle = gradient
  for (let i=0; i<126; i++) {
    const x=i/126
    const shape = Math.exp(-(((x-.28)*12)**2)) + .52*Math.exp(-(((x-.47)*17)**2))
      + .9*Math.exp(-(((x-.65)*13)**2)) + .38*Math.exp(-(((x-.82)*19)**2))
    const height = levels ? Math.min(170,6+Math.abs(levels[4*i]-128)*4)
      : 6+(7+147*shape)*(.25+.75*Math.abs(Math.sin(i*17)*Math.cos(i/5)))
    wave.beginPath()
    wave.roundRect(i*10+2,90-height/2,5.5,height,3)
    wave.fill()
  }
}
drawWave()

// Convert browser-specific containers to bounded mono PCM for both backends.
async function toWave(blob) {
  const context = new OfflineAudioContext(1, 1, 16000)
  const decoded = await context.decodeAudioData(await blob.arrayBuffer())
  const samples = decoded.getChannelData(0)
  const buffer = new ArrayBuffer(44+samples.length*2)
  const view = new DataView(buffer)
  const tag = (i,s) => [...s].forEach((c,j)=>view.setUint8(i+j,c.charCodeAt(0)))
  const u32 = (i,n) => view.setUint32(i,n,true)
  const u16 = (i,n) => view.setUint16(i,n,true)
  tag(0,'RIFF'); u32(4,buffer.byteLength-8); tag(8,'WAVE'); tag(12,'fmt ')
  u32(16,16); u16(20,1); u16(22,1); u32(24,16000); u32(28,32000)
  u16(32,2); u16(34,16); tag(36,'data'); u32(40,samples.length*2)
  samples.forEach((v,i)=>view.setInt16(44+i*2,Math.max(-1,Math.min(1,v))*32767,true))
  return new Blob([buffer],{type:'audio/wav'})
}

async function transcribe(blob) {
  status('Transcribing…')
  try {
    const data = new FormData()
    data.append('audio',await toWave(blob),'input.wav')
    const result = await request('transcribe',data)
    $('duration').textContent = result.duration + ' s'
    if (result.kept != null) $('duration').title = result.kept + ' s retained by VAD'
    $('latency').textContent = result.ms + ' ms'
    await send(result.text)
  } catch(error) {
    $('error').textContent = error.message
    status()
  }
}

$('sample').onclick = async () => {
  synth?.cancel()
  $('error').textContent = ''
  status('Playing sample…')
  try {
    sample.currentTime = 0
    await sample.play()
    await new Promise(resolve => sample.onended = resolve)
    await transcribe(await (await fetch('sample.wav')).blob())
  } catch(error) {
    $('error').textContent = 'Could not play sample. ' + error.message
    status()
  }
}

function releaseMic() {
  clearTimeout(stopTimer)
  recorder?.stream.getTracks().forEach(track => track.stop())
  recorder = null
  audioContext?.close()
  audioContext = null
  drawWave()
}
function stop() {
  if (recorder?.state === 'recording') recorder.stop()
}

$('mic').onclick = async () => {
  if (recorder) return stop()
  synth?.cancel()
  $('error').textContent = ''
  status('Opening microphone…')
  let stream
  try {
    stream = await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:true}})
    recorder = new MediaRecorder(stream)
    audioContext = new AudioContext()
    analyzer = audioContext.createAnalyser()
    analyzer.fftSize = 512
    audioContext.createMediaStreamSource(stream).connect(analyzer)
    const chunks = []
    recorder.ondataavailable = e => chunks.push(e.data)
    recorder.onstop = () => {
      const clip = new Blob(chunks, {type:recorder.mimeType})
      releaseMic()
      transcribe(clip)
    }
    recorder.start()
    status('Listening…')
    stopTimer = setTimeout(stop,15000)
    const data = new Uint8Array(512)
    let lastVoice = 0
    // Energy endpointing only stops capture. Silero detects speech on the server.
    function monitor(now) {
      if (recorder?.state !== 'recording') return
      analyzer.getByteTimeDomainData(data)
      drawWave(data)
      const rms = Math.sqrt(data.reduce((sum,v) => sum+(v-128)**2,0)/data.length)/128
      if (rms > .03) lastVoice = now
      if (lastVoice && now-lastVoice > 1400) stop()
      else requestAnimationFrame(monitor)
    }
    requestAnimationFrame(monitor)
  } catch {
    stream?.getTracks().forEach(track => track.stop())
    releaseMic()
    $('error').textContent = 'Microphone unavailable. Check browser permissions or try the sample.'
    status()
  }
}

// Keep late predictions from an earlier stroke out of the current drawing.
const pad = $('pad'), ctx = pad.getContext('2d',{willReadFrequently:true})
let inkVersion=0, digit=null, code='', activePointer=null
function renderCode() {
  $('code').replaceChildren()
  for (const char of code.padEnd(4,'·')) {
    const slot = document.createElement('span')
    slot.textContent = char
    $('code').append(slot)
  }
  $('undo').disabled = !code
  $('add').disabled = digit === null || code.length===4
  $('submitID').disabled = busy || code.length!==4
}
function invalidate() {
  inkVersion++
  digit=null
  $('guess').textContent='–'
  $('score').textContent='Waiting for ink'
  $('inkError').textContent=''
  renderCode()
}
function clearInk() {
  ctx.clearRect(0,0,144,144)
  invalidate()
}
pad.onpointerdown = e => {
  if (activePointer!==null) return
  invalidate()
  activePointer=e.pointerId
  pad.setPointerCapture(activePointer)
  ctx.beginPath()
  ctx.moveTo(e.offsetX,e.offsetY)
}
pad.onpointermove = e => {
  if (e.pointerId!==activePointer) return
  ctx.lineWidth=15
  ctx.strokeStyle='#14232e'
  ctx.lineCap=ctx.lineJoin='round'
  ctx.lineTo(e.offsetX,e.offsetY)
  ctx.stroke()
}
pad.onpointercancel = () => {activePointer=null;clearInk()}
pad.onpointerup = async e => {
  if (e.pointerId!==activePointer) return
  activePointer=null
  const version=inkVersion
  const rgba=ctx.getImageData(0,0,144,144).data
  const pixels=Array.from({length:144*144},(_,i)=>rgba[i*4+3])
  $('score').textContent='Reading…'
  try {
    const result=await request('digit',{pixels})
    if (version!==inkVersion) return
    digit=result.digit
    $('guess').textContent=digit
    $('score').textContent=(result.score*100).toFixed(1)+'% score'
    renderCode()
  } catch(error) {
    if (version!==inkVersion) return
    $('inkError').textContent=error.message
    $('score').textContent='Try again'
  }
}
$('clearPad').onclick=clearInk
$('add').onclick=()=>{code+=digit;clearInk()}
$('undo').onclick=()=>{code=code.slice(0,-1);renderCode()}
$('submitID').onclick=async()=>{
  const sent=code
  if (await send(sent) && code===sent) { code='';clearInk() }
}
renderCode()
