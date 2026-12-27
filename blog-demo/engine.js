(function (root) {
  'use strict';
  function decode(text) {
    const bytes = Uint8Array.from(atob(text), c => c.charCodeAt(0));
    const view = new DataView(bytes.buffer);
    return Float32Array.from({length: bytes.length / 4}, (_, i) => view.getFloat32(i * 4, true));
  }
  function feedback(guess, answer) {
    const count = {}, marks = Array(5).fill('B');
    for (const c of answer) count[c] = (count[c] || 0) + 1;
    for (let i=0;i<5;i++) if(guess[i]===answer[i]) { marks[i]='G'; count[guess[i]]--; }
    for (let i=0;i<5;i++) if(marks[i]!=='G' && count[guess[i]]>0) { marks[i]='M'; count[guess[i]]--; }
    return marks.join('');
  }
  function observe(history) {
    const x = new Float32Array(417);
    x[0] = history.length / 5;
    for (const {word, marks} of history) {
      const frequency = new Uint8Array(26);
      for (let i=0;i<5;i++) {
        const c=word.charCodeAt(i)-97, offset={G:1,M:131,B:261}[marks[i]];
        x[offset+i*26+c]=1;
        if(marks[i]!=='B') frequency[c]++;
      }
      for(let c=0;c<26;c++) x[391+c]=Math.max(x[391+c],frequency[c]/5);
    }
    return x;
  }
  class Policy {
    constructor(model) {
      this.model=model;
      this.layers=model.layers.map(l=>({...l,weight:decode(l.weight),bias:decode(l.bias)}));
      this.letters=model.words.map(w=>Array.from(w,c=>c.charCodeAt(0)-97));
    }
    predict(history, {avoidRepeats=false}={}) {
      const observation=observe(history);
      let x=observation;
      for(let k=0;k<this.layers.length;k++) {
        const l=this.layers[k], y=new Float32Array(l.outputs);
        for(let j=0;j<l.outputs;j++) {
          let sum=l.bias[j], offset=j*l.inputs;
          for(let i=0;i<l.inputs;i++) sum+=l.weight[offset+i]*x[i];
          y[j]=k<2?Math.tanh(sum):sum;
        }
        x=y;
      }
      for(let i=0;i<130;i++) x[i]+=this.model.greenBias*observation[1+i];
      const scores=this.letters.map(ids=>ids.reduce((sum,c,i)=>sum+x[i*26+c],0));
      // EXPERIMENT 11 — NO-REPEAT ABLATION
      // Exclude previously played words before normalising the distribution.
      if(avoidRepeats){
        const played=new Set(history.map(turn=>turn.word));
        this.model.words.forEach((word,i)=>{if(played.has(word))scores[i]=-Infinity;});
      }
      // END EXPERIMENT 11
      const maximum=Math.max(...scores);
      const weights=scores.map(s=>Math.exp(s-maximum)), total=weights.reduce((a,b)=>a+b,0);
      const top=scores.map((_,i)=>i).sort((a,b)=>scores[b]-scores[a]).slice(0,8)
        .map(i=>({word:this.model.words[i],probability:weights[i]/total}));
      return {top, observation, word:top[0].word};
    }
  }
  const api={Policy,feedback,observe};
  if(typeof module!=='undefined') module.exports=api;
  else root.WordleEngine=api;
})(globalThis);
