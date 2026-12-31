const $=id=>document.getElementById(id), bot=session(), synth=window.speechSynthesis
function bubble(text,user=false){
 const el=document.createElement('div')
 el.className='bubble'+(user?' you':'')
 el.textContent=text
 $('chat').append(el)
 $('chat').scrollTop=$('chat').scrollHeight
}
bubble('Hi, I’m your delivery assistant. Say “Track my order” or draw your order number to get started.')
function send(s){
 if(!s.trim()) return
 bubble(s,true)
 const start=performance.now(),r=bot(s),ms=performance.now()-start
 bubble(r.text)
 $('trace').textContent=['Action   '+r.intent,'Order    '+(r.id||'—'),'State    '+r.step,'Logic    '+ms.toFixed(2)+' ms'].join('\n')
 synth?.cancel()
 if(synth && $('voice').checked){
 const u=new SpeechSynthesisUtterance(r.text.replace(/\d{4}/g,x=>x.split('').join(' ')))
 u.lang='en-IN'
 synth.speak(u)
 }
}
$('reset').onclick=()=>{synth?.cancel();location.reload()}
$('voice').onchange=()=>synth?.cancel()
document.querySelector('form').onsubmit=e=>{e.preventDefault();send($('msg').value);$('msg').value=''}
const Recognition=window.SpeechRecognition||window.webkitSpeechRecognition
if(!Recognition){$('mic').disabled=true;$('status').textContent='Voice unavailable. Use text or drawing.'}
$('mic').onclick=()=>{
 synth?.cancel()
 const rec=new Recognition()
 rec.lang='en-IN'
 $('mic').disabled=true
 $('status').textContent='Listening…'
 rec.onresult=e=>{send(e.results[0][0].transcript);$('status').textContent='Tap to speak again'}
 rec.onerror=e=>$('status').textContent='Speech error ('+e.error+'). Try typing.'
 rec.onend=()=>{$('mic').disabled=false}
 rec.start()
}
const pad=$('pad'),ctx=pad.getContext('2d',{willReadFrequently:true})
let down=false,digit=null,code=''
function update(){
 $('code').textContent=code.padEnd(4,'_')
 $('add').disabled=digit===null||code.length===4
 $('add').textContent=digit===null?'Add digit':'Add '+digit
 $('submitID').disabled=code.length!==4
}
function clearInk(){ctx.clearRect(0,0,144,144);digit=null;update()}
pad.onpointerdown=e=>{
 pad.setPointerCapture(e.pointerId)
 down=true
 ctx.beginPath();ctx.moveTo(e.offsetX,e.offsetY)
}
pad.onpointermove=e=>{
 if(!down)return
 ctx.lineWidth=15;ctx.strokeStyle='white';ctx.lineCap=ctx.lineJoin='round'
 ctx.lineTo(e.offsetX,e.offsetY);ctx.stroke()
}
pad.onpointerup=()=>{
 down=false
 const data=ctx.getImageData(0,0,144,144).data
 let l=144,t=144,r=-1,b=-1
 for(let i=0;i<144*144;i++)if(data[4*i+3]){
 const x=i%144,y=Math.floor(i/144)
 l=Math.min(l,x);r=Math.max(r,x);t=Math.min(t,y);b=Math.max(b,y)
 }
 if(b<=t)return
 const w=r-l+1,h=b-t+1,scale=Math.min(96/w,128/h)
 const pixels=Array(64).fill(0)
 for(let y=t;y<=b;y++)for(let x=l;x<=r;x++){
 const col=Math.floor(4+(x-(l+r)/2)*scale/16),row=Math.floor(4+(y-(t+b)/2)*scale/16)
 pixels[row*8+col]+=data[(y*144+x)*4+3]/255*scale*scale/256
 }
 const scores=model[0].map((weights,k)=>weights.reduce((sum,v,i)=>sum+v*Math.min(1,pixels[i]),model[1][k]))
 digit=scores.indexOf(Math.max(...scores));update()
}
$('clearPad').onclick=clearInk
$('add').onclick=()=>{code+=digit;clearInk()}
$('undo').onclick=()=>{code=code.slice(0,-1);update()}
$('submitID').onclick=()=>{send(code);code='';clearInk()}
