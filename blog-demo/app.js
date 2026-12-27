'use strict';
const $=id=>document.getElementById(id), model=window.WORDLE_MODEL;
const policy=new WordleEngine.Policy(model), dictionary=new Set(model.words);
let answer='',history=[],mode='agent',finished=false,timer=null,prediction=null,inspected=-1,showHints=false;
// EXPERIMENT 11 — NO-REPEAT ABLATION
// Keep the original policy as the default. A rule change restarts the same answer.
let avoidRepeats=false;
const predict=()=>policy.predict(history,{avoidRepeats});
// END EXPERIMENT 11
if(new URLSearchParams(location.search).get('embed')==='1')document.body.classList.add('embedded');
function stop(){clearInterval(timer);timer=null;$('auto').textContent='▶ Auto play';$('auto').setAttribute('aria-pressed','false');}
function start(chosen){stop();answer=chosen||model.answers[crypto.getRandomValues(new Uint32Array(1))[0]%model.answers.length];history=[];finished=false;inspected=-1;showHints=false;$('guess').value='';prediction=predict();render();$('status').textContent=mode==='agent'?'Ready for the first guess.':'Enter any five-letter word in the dictionary.';}
function percent(p){return (100*p).toFixed(p<.001?3:2)+'%';}
function inspect(index){stop();inspected=index;render();}
function render(){
  $('agentMode').setAttribute('aria-pressed',String(mode==='agent'));$('humanMode').setAttribute('aria-pressed',String(mode==='human'));
  $('agentControls').hidden=mode!=='agent';$('humanControls').hidden=mode!=='human';
  $('step').disabled=finished;$('auto').disabled=finished;$('guess').disabled=finished;$('guessForm').querySelector('button').disabled=finished;$('reveal').hidden=finished;
  $('turnLabel').textContent=finished?(history.at(-1)?.word===answer?'SOLVED':'GAME OVER'):`TURN ${history.length+1} OF 5`;
  $('board').replaceChildren();
  for(let i=0;i<5;i++){
    const row=document.createElement(history[i]?'button':'div');row.className='board-row'+(history[i]?' played':'')+(inspected===i?' selected':'');
    if(history[i]){row.title='Inspect probabilities before turn '+(i+1);row.onclick=()=>inspect(i);row.setAttribute('aria-label',`Turn ${i+1}, ${history[i].word.toUpperCase()}. ${[...history[i].marks].map((m,j)=>history[i].word[j]+': '+({G:'correct',M:'elsewhere',B:'absent or extra'})[m]).join(', ')}`);}
    for(let j=0;j<5;j++){const tile=document.createElement('span');tile.className='tile '+(history[i]?.marks[j]||'');tile.textContent=history[i]?.word[j]||'';tile.style.setProperty('--i',j);row.append(tile);}
    $('board').append(row);
  }
  const selected=inspected>=0?history[inspected].prediction:prediction;
  const before=inspected>=0?history.slice(0,inspected):history;
  const hide=mode==='human'&&!showHints;
  $('policyTurn').textContent=inspected>=0?`Before turn ${inspected+1}`:finished?'Before final guess':`Before turn ${history.length+1}`;
  $('probTitle').textContent=hide?'Your move.':inspected>=0?'At this turn…':'What would it guess?';
  $('probDescription').textContent=hide?'Play without hints, or reveal what the agent would choose on your board.':'The agent scores all 8,507 dictionary words, then chooses the most probable one.';
  $('candidates').replaceChildren();
  if(!hide)for(const c of selected.top.slice(0,6)){
    const row=document.createElement('div');row.className='candidate';
    const word=document.createElement('span');word.className='word';word.textContent=c.word.toUpperCase();
    const bar=document.createElement('span');bar.className='bar';const fill=document.createElement('i');fill.style.width=(100*c.probability)+'%';bar.append(fill);
    const value=document.createElement('span');value.className='percent';value.textContent=percent(c.probability);row.append(word,bar,value);$('candidates').append(row);
  }
  const x=WordleEngine.observe(before),greens=Array(5).fill('·'),counts=[];
  for(let i=0;i<5;i++)for(let c=0;c<26;c++)if(x[1+i*26+c])greens[i]=String.fromCharCode(65+c);
  $('greens').replaceChildren(...greens.map(c=>{const s=document.createElement('span');s.textContent=c;if(c!=='·')s.className='known';return s;}));
  for(let c=0;c<26;c++)if(x[391+c])counts.push(String.fromCharCode(65+c)+' ≥ '+Math.round(x[391+c]*5));
  const absent=[];
  for(let c=0;c<26;c++)if(!x[391+c]&&[0,1,2,3,4].some(i=>x[261+i*26+c]))absent.push(String.fromCharCode(65+c));
  const clueText=[];
  if(counts.length)clueText.push('Known counts: '+counts.join(' · '));
  if(absent.length)clueText.push('Absent letters: '+absent.join(', '));
  $('clues').textContent=clueText.length?clueText.join('. '):'No clues yet.';
  $('hint').textContent=showHints?'Hide agent suggestions':'Show agent suggestions';
  renderKeyboard();
}
function play(word){
  if(finished)return;
  word=word.toLowerCase().trim();
  if(!/^[a-z]{5}$/.test(word)||!dictionary.has(word)){$('status').textContent='Choose a five-letter word from the dictionary.';return;}
  const marks=WordleEngine.feedback(word,answer);
  history.push({word,marks,prediction});finished=word===answer||history.length===5;inspected=-1;
  if(finished){stop();inspected=history.length-1;}else prediction=predict();
  $('guess').value='';render();
  const row=$('board').children[history.length-1];for(const tile of row.children)tile.classList.add('pop');
  $('status').textContent=word===answer?`${answer.toUpperCase()} — solved in ${history.length} ${history.length===1?'guess':'guesses'}.`:finished?`Out of turns. The answer was ${answer.toUpperCase()}.`:`${word.toUpperCase()} gives ${[...marks].filter(m=>m==='G').length} green and ${[...marks].filter(m=>m==='M').length} yellow tiles.`;
}
function renderKeyboard(){
  $('keyboard').replaceChildren();const marks={};for(const t of history)for(let i=0;i<5;i++){const m=t.marks[i],c=t.word[i];if(!marks[c]||'BMG'.indexOf(m)>'BMG'.indexOf(marks[c]))marks[c]=m;}
  for(const keys of ['qwertyuiop','asdfghjkl','↵zxcvbnm⌫']){
    const row=document.createElement('div');row.className='key-row';
    for(const c of keys){const b=document.createElement('button');b.type='button';b.textContent=c.toUpperCase();b.className=(marks[c]||'')+('↵⌫'.includes(c)?' wide':'');b.disabled=finished;b.setAttribute('aria-label',c==='↵'?'Submit guess':c==='⌫'?'Delete letter':c);b.onclick=()=>{if(c==='↵')play($('guess').value);else if(c==='⌫')$('guess').value=$('guess').value.slice(0,-1);else if($('guess').value.length<5)$('guess').value+=c;};row.append(b);}$('keyboard').append(row);
  }
}
$('step').onclick=()=>play(prediction.word);
$('auto').onclick=()=>{if(timer){stop();return;}$('auto').textContent='Ⅱ Pause';$('auto').setAttribute('aria-pressed','true');timer=setInterval(()=>play(prediction.word),1700);play(prediction.word);};
$('newGame').onclick=()=>start();
$('example').onclick=()=>start('stone');
$('agentMode').onclick=()=>{mode='agent';start();};$('humanMode').onclick=()=>{mode='human';start();$('guess').focus();};
$('guessForm').onsubmit=e=>{e.preventDefault();play($('guess').value);};
$('hint').onclick=()=>{showHints=!showHints;render();};
$('reveal').onclick=()=>{stop();finished=true;if(history.length)inspected=history.length-1;render();$('status').textContent=`The answer was ${answer.toUpperCase()}. Start a new game to try again.`;};
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
// EXPERIMENT 11 — Apply the ablation to future guesses and shown probabilities.
$('noRepeat').onchange=()=>{
  avoidRepeats=$('noRepeat').checked;
  $('runSummary').textContent=avoidRepeats?'Experiment 11 · Same weights, no repeated guesses · 73.49% held-out wins':'Experiment 10 · 1,000 iterations · 70.31% held-out wins';
  start(answer);
};
// END EXPERIMENT 11
start();
