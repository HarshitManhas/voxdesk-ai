const samples = {
  track: ['track my order','where is my package','check delivery status','when will my parcel arrive','where is it','estimated arrival time'],
  reschedule: ['change my delivery date','reschedule my order','deliver it tomorrow','move delivery to friday','postpone my parcel','can i get it another day'],
  human: ['talk to a human','speak to a person','customer support','connect me to an agent'],
  greeting: ['hello','hi','hey','good morning']
}
const docs = Object.entries(samples).flatMap(([label,rows])=>rows.map(row=>({label,words:row.split(' ')})))
const weights = new Map()
for(const {words} of docs) for(const w of words)
  weights.set(w,1+Math.log((docs.length+1)/(1+docs.filter(d=>d.words.includes(w)).length)))
function classify(input){
  const terms = new Set(input.split(' ').filter(w=>weights.has(w)))
  const norm = words=>Math.sqrt([...words].reduce((sum,w)=>sum+weights.get(w)**2,0))
  let best = {label:'unknown',score:0}
  for(const {label,words} of docs){
    const dot = words.reduce((sum,w)=>sum+(terms.has(w)?weights.get(w)**2:0),0)
    const score = dot/(norm(terms)*norm(words)||1)
    if(score>best.score) best={label,score}
  }
  if(best.score<0.44 || ![...terms].some(w=>weights.get(w)>2.1)) best.label='unknown'
  return best
}
function session(){
  const orders={'4821':'today, 4 to 6 PM','7352':'tomorrow, 10 AM to noon'}
  let id, pending, day, confirm=false
  return input=>{
    const s=input.toLowerCase().replace(/[^a-z0-9]+/g,' ').trim()
    const {label,score}=classify(s)
    const reply=(text,intent=pending||label)=>({text,intent,score,id,day,step:confirm?'Confirm change':pending?(!id?'Need order ID':'Need day'):'Ready'})
    function finish(text,intent=pending){
      pending=day=undefined
      confirm=false
      return reply(text,intent)
    }
    if(/\b(no|cancel|stop|never mind|nevermind)\b/.test(s))
      return finish('No changes made. How else can I help?','cancel')
    if(label==='human') return finish('This demo would transfer you to support now. No call was placed.','human')
    if(confirm && /^(yes|confirm|yes please|go ahead|yes confirm)$/.test(s)){
      orders[id]=day+', 10 AM to noon'
      return finish('Done. Order '+id+' is scheduled for '+orders[id]+'.','confirmed')
    }
    const digits=s.replace(/\b(zero|one|two|three|four|five|six|seven|eight|nine)\b/g,w=>'zero one two three four five six seven eight nine'.split(' ').indexOf(w)).replace(/(\d) +(?=\d)/g,'$1').match(/\b\d{4,}\b/)?.[0]
    const date=s.match(/\b(tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b/)?.[0]
    if(label==='track'||label==='reschedule'){
      if(label!==pending) day=undefined
      pending=label
      confirm=false
    }
    if(digits){
      id=orders[digits]?digits:undefined
      confirm=false
      pending ||= 'track'
      if(!id) return reply('I can’t find that order. Try 4821 or 7352.')
    }
    if(!pending && date && id) pending='reschedule'
    if(!pending) return reply(label==='greeting'?'Hello! Which order can I help with?':'I can track a package or change its delivery day. Which would you like?')
    if(pending==='reschedule' && date) day=date
    if(!id) return reply('What’s your four-digit order number?')
    if(pending==='track') return finish('Order '+id+' is in transit. Delivery is due '+orders[id]+'.')
    if(!day) return reply('Which day works? Say tomorrow or a weekday.')
    confirm=true
    return reply('Move order '+id+' to '+day+', 10 AM to noon? Say yes or no.')
  }
}
if(typeof module!=='undefined') module.exports=session
