// Hand calculations. Bag of words and TF-IDF use your text; the rest use small toy numbers.
const f=x=>x.toFixed(3);
const soft=s=>{const e=s.map(Math.exp),t=e.reduce((a,b)=>a+b);return e.map(x=>x/t);};
const softSteps=(s)=>`scores = [${s.map(f)}]\ne^score = [${s.map(x=>f(Math.exp(x)))}]\nsum = ${f(s.reduce((a,x)=>a+Math.exp(x),0))}\nprobability = e^score / sum = [${soft(s).map(f)}]`;
function attn(){
  const X=[[1,0],[0,1],[1,1]], q=X[0];
  const s=X.map(k=>(q[0]*k[0]+q[1]*k[1])/Math.SQRT2), w=soft(s);
  const out=[0,1].map(d=>X.reduce((a,v,i)=>a+w[i]*v[d],0));
  return `Toy vectors: cat=[1,0] sat=[0,1] mat=[1,1], with Q = K = V\nQuery "cat". Score = Q·K / √2\n${softSteps(s)}\nOutput = Σ probability × V = [${out.map(f)}]`;
}
function calc(key,text){
  const docs=lines(text), d=docs[0]||[], w=d[0];
  if((key==='bow'||key==='tfidf')&&!w) return 'Type some words first.';
  const n=d.filter(x=>x===w).length, df=docs.filter(x=>x.includes(w)).length;
  const idf=Math.log((1+docs.length)/(1+df))+1;
  if(key==='bow') return `Sentence 1: ${d.join(' | ')}\ncount("${w}") = ${n}\nRepeat for every word in the vocabulary.`;
  if(key==='tfidf') return `Word "${w}" in sentence 1\nTF = ${n} / ${d.length} = ${f(n/d.length)}\nIDF = ln((1 + ${docs.length}) / (1 + ${df})) + 1 = ${f(idf)}\nTF-IDF = ${f(n/d.length)} × ${f(idf)} = ${f(n/d.length*idf)}`;
  if(key==='w2v'){
    const p=1/(1+Math.exp(-.22)), g=.1*(1-p);
    return `Toy pair: v=[0.5, 0.2], u=[0.4, 0.1], real neighbours (label 1)\nv·u = 0.5×0.4 + 0.2×0.1 = 0.22\nsigmoid(0.22) = ${f(p)}\nstep = 0.1 × (1 − ${f(p)}) = ${f(g)}\nnew v = v + step×u = [${f(.5+g*.4)}, ${f(.2+g*.1)}]\nnew u = u + step×v = [${f(.4+g*.5)}, ${f(.1+g*.2)}]`;
  }
  if(key==='decoder'){
    const t=Number($('temp').value);
    return `Toy scores for 3 next words: [2, 1, 0], temperature ${t}\nDivide each score by the temperature first.\n${softSteps([2,1,0].map(x=>x/t))}`;
  }
  if(key==='tokens') return 'Toy vocabulary: {play: 0, ##ing: 1}\n"playing" → play + ##ing → [0, 1]';
  if(key==='encoder') return attn()+'\nThe encoder uses all words.';
  if(key==='encdec') return attn()+'\nIn cross-attention, Q comes from the decoder and K, V from the encoder.';
  return attn();
}
const prev=show;
show=function(){
  prev();
  const has=current!=='compare';
  $('calcbox').hidden=!has;
  if(has) $('calc').textContent=calc(current,$('in').value);
};
const run=$('run').onclick;
$('run').onclick=()=>{ if(current!=='compare') $('calc').textContent=calc(current,$('in').value); return run(); };
onhashchange=show;show();
