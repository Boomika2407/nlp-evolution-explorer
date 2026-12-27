const $=id=>document.getElementById(id);
const esc=s=>String(s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const words=s=>s.toLowerCase().match(/[\p{L}\p{N}']+/gu)||[];
const lines=s=>s.split(/[\n.]+/).map(words).filter(l=>l.length);
const table=(head,rows)=>`<table><tr>${head.map(h=>`<th>${esc(h)}</th>`).join('')}</tr>${rows.map(r=>`<tr>${r.map(c=>`<td>${esc(c)}</td>`).join('')}</tr>`).join('')}</table>`;
const bars=list=>list.map(([w,p])=>`<div class="bar"><span>${esc(w)}</span><span><i style="display:block;height:100%;width:${p*100}%"></i></span><span>${(p*100).toFixed(1)}%</span></div>`).join('');
const lib=()=>import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.5');
const cache={};const once=(k,f)=>cache[k]||(cache[k]=f().catch(e=>{delete cache[k];throw e}));

function bagOfWords(text){
  // count each vocabulary word per sentence
  const docs=lines(text), vocab=[...new Set(docs.flat())];
  return table(vocab,docs.map(d=>vocab.map(v=>d.filter(w=>w===v).length)));
}
function tfidf(text){
  // weight = term frequency x rarity
  const docs=lines(text), vocab=[...new Set(docs.flat())];
  return table(vocab,docs.map(d=>vocab.map(v=>{
    const tf=d.filter(w=>w===v).length/d.length;
    const df=docs.filter(x=>x.includes(v)).length;
    return (tf*(Math.log((1+docs.length)/(1+df))+1)).toFixed(2);
  })));
}
function word2vec(text){
  // train tiny 2D word vectors
  const docs=lines(text), vocab=[...new Set(docs.flat())];
  const rnd=()=>[Math.random()-.5,Math.random()-.5];
  const V=vocab.map(rnd), U=vocab.map(rnd);
  const train=(c,o,label)=>{
    const v=V[c],u=U[o];
    const g=.05*(label-1/(1+Math.exp(-(v[0]*u[0]+v[1]*u[1]))));
    for(let k=0;k<2;k++){const t=v[k];v[k]+=g*u[k];u[k]+=g*t;}
  };
  for(let epoch=0;epoch<300;epoch++) for(const d of docs) d.forEach((w,i)=>{
    for(let j=Math.max(0,i-2);j<=Math.min(d.length-1,i+2);j++) if(i!==j){
      const c=vocab.indexOf(w);
      train(c,vocab.indexOf(d[j]),1);
      train(c,Math.floor(Math.random()*vocab.length),0);
    }
  });
  const m=Math.max(...V.flat().map(Math.abs))||1;
  return `<svg viewBox="-120 -110 240 220">${V.map((v,i)=>`<g transform="translate(${v[0]/m*95},${v[1]/m*95})"><circle r="2" fill="#ea580c"/><text x="3" font-size="8">${esc(vocab[i])}</text></g>`).join('')}</svg>`;
}
async function encoder(text){
  // DistilBERT guesses the [MASK] word
  if(!text.includes('[MASK]')) return 'Put [MASK] where the missing word goes.';
  const fill=await once('bert',async()=>(await lib()).pipeline('fill-mask','Xenova/distilbert-base-uncased'));
  const res=await fill(text,{top_k:5});
  return bars(res.map(r=>[r.token_str,r.score]));
}
async function decoder(text){
  // DistilGPT-2 scores every possible next token
  const [tok,model]=await once('gpt',async()=>{const t=await lib();return Promise.all([t.AutoTokenizer.from_pretrained('Xenova/distilgpt2'),t.AutoModelForCausalLM.from_pretrained('Xenova/distilgpt2',{dtype:'q8'})]);});
  const inputs=await tok(text);
  const {logits}=await model(inputs);
  const [,n,size]=logits.dims;
  const last=Array.from(logits.data.slice((n-1)*size,n*size));
  const max=last.reduce((a,b)=>Math.max(a,b));
  const temp=Number($('temp').value)||1;
  const exp=last.map(x=>Math.exp((x-max)/temp)), sum=exp.reduce((a,b)=>a+b);
  const top=exp.map((e,i)=>[i,e/sum]).sort((a,b)=>b[1]-a[1]).slice(0,5);
  const ids=Array.from(inputs.input_ids.data,Number);
  const t=ids.map(i=>tok.decode([i]));
  return '<h4>Next-token probabilities</h4>'+bars(top.map(([i,p])=>[tok.decode([i]),p]))+
   '<h4>Causal mask: each token sees only itself and earlier ones</h4>'+table(['',...t],t.map((w,r)=>[w,...t.map((_,c)=>c<=r?'■':'')]));
}
async function encdec(text){
  // T5 encodes English, then decodes French
  const t5=await once('t5',async()=>(await lib()).pipeline('text2text-generation','Xenova/t5-small'));
  const res=await t5('translate English to French: '+text,{max_new_tokens:60});
  return `<p><b>Encoder reads:</b> ${esc(text)}</p><p><b>Decoder writes:</b> ${esc(res[0].generated_text)}</p>`;
}

const pages={
 bow:['Bag of words',bagOfWords,'Counts each word, one row per sentence.','I love coffee. I love tea','Order and meaning are lost.'],
 tfidf:['TF-IDF',tfidf,'Gives rarer words more weight.','coffee is hot. tea is hot. coffee is bitter','Still no meaning.'],
 w2v:['Word2Vec',word2vec,'A tiny skip-gram model trained on your sentences. Similar contexts tend to move words closer.','king rules the land. queen rules the land. dog chases the ball. cat chases the ball','Tiny data gives rough, changing maps. Each word has only one vector.'],
 encoder:['Encoder (DistilBERT)',encoder,'Reads both sides of a blank.','The farmer grows [MASK] on the hill.','Fills gaps but does not write long text.'],
 decoder:['Decoder (DistilGPT-2)',decoder,'Predicts what comes next, left to right.','The weather today is','A small old model, so it can be wrong.'],
 encdec:['Encoder-decoder (T5)',encdec,'Encodes English, decodes French.','The book is on the table.','Best with short, simple sentences.']
};
let current;
$('run').onclick=async()=>{
  const key=current,text=$('in').value.trim();
  if(!text){$('out').textContent='Type something first.';return;}
  $('out').textContent='Working… the first model run downloads files and can take a while.';
  let html;
  try{html=await pages[key][1](text);}catch(e){html=esc('Could not run: '+e.message);}
  if(key===current) $('out').innerHTML=html;
};
function show(){
  current=pages[location.hash.slice(1)]?location.hash.slice(1):'bow';
  const [name,fn,about,example,limit]=pages[current];
  $('tabs').innerHTML=Object.entries(pages).map(([k,p])=>`<a href="#${k}" class="${k===current?'on':''}">${p[0]}</a>`).join('');
  $('title').textContent=name;$('about').textContent=about;$('limit').textContent='Limitation: '+limit;
  $('in').value=example;$('out').innerHTML='';$('code').textContent=fn.toString();
  $('arch').innerHTML=diagrams[current];
  $('run').onclick();
}
onhashchange=show;show();
