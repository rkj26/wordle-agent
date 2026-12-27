const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const context={window:{}};
vm.runInNewContext(fs.readFileSync(__dirname+'/model.js','utf8'),context);
const {Policy,feedback,observe}=require('./engine.js');
const policy=new Policy(context.window.WORDLE_MODEL);
const fixtures=JSON.parse(fs.readFileSync(__dirname+'/fixtures.json','utf8'));
let passed=0,failed=0,maxError=0;
for(const fixture of fixtures){
  try{
    const history=[];
    for(const turn of fixture.turns){
      const actual=policy.predict(history);
      assert.equal(actual.word,turn.word);
      actual.observation.forEach((v,i)=>assert.ok(Math.abs(v-turn.observation[i])<1e-7));
      for(let i=0;i<8;i++){
        assert.equal(actual.top[i].word,turn.top[i][0]);
        const error=Math.abs(actual.top[i].probability-turn.top[i][1]);
        maxError=Math.max(maxError,error);assert.ok(error<2e-5);
      }
      const marks=feedback(actual.word,fixture.answer);
      assert.equal(marks,turn.feedback);
      history.push({word:actual.word,marks});
    }
    passed++;
  }catch(error){ failed++;console.error(fixture.answer,error.message); }
}
for(const [guess,answer,expected] of [['alley','apple','GMBMB'],['eerie','river','MBMMB'],['apple','apple','GGGGG']]){
  try{assert.equal(feedback(guess,answer),expected);passed++;}catch(e){failed++;console.error(e.message);}
}
// EXPERIMENT 11 — Compare masked browser games with the PyTorch ablation.
const noRepeatRows=fs.readFileSync(__dirname+'/no_repeat_games.csv','utf8').trim().split(/\r?\n/).slice(1);
for(const row of noRepeatRows){
  const [enabled,answer,won,turns,repeats,guesses]=row.split(',');
  if(enabled!=='True')continue;
  try{
    const history=[];
    for(const expected of guesses.split(' ')){
      const actual=policy.predict(history,{avoidRepeats:true});
      assert.equal(actual.word,expected);
      assert.ok(!history.some(turn=>turn.word===actual.word));
      assert.ok(actual.top.every(candidate=>!history.some(turn=>turn.word===candidate.word)));
      history.push({word:actual.word,marks:feedback(actual.word,answer)});
    }
    passed++;
  }catch(error){failed++;console.error('No-repeat',answer,error.message);}
}
// END EXPERIMENT 11
console.log(`Total ${passed+failed} | Passed ${passed} | Failed ${failed} | Max probability error ${maxError}`);
process.exitCode=failed?1:0;
