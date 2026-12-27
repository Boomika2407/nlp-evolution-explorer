async function tokens(text){
  const tok=await once('tok',async()=>(await lib()).AutoTokenizer.from_pretrained('Xenova/distilbert-base-uncased'));
  return tok.encode(text).map(id=>`<span class="tk">${esc(tok.decode([id]))}<small>${id}</small></span>`).join('');
}
async function attention(text){
  const r=await fetch('attention',{method:'POST',body:JSON.stringify({text})}).catch(()=>null);
  if(!r||!r.ok) return 'Start the site with <code>python server.py</code> to see attention.';
  const d=await r.json();
  window.pick=i=>{
    const max=Math.max(...d.attention[i]);
    $('heat').innerHTML=d.tokens.map((t,j)=>`<button class="tk" onclick="pick(${j})" style="background:rgba(251,140,30,${d.attention[i][j]/max});outline:${i===j?'3px solid #1c1917':'none'}">${esc(t)}<small>${(d.attention[i][j]*100).toFixed(0)}%</small></button>`).join('');
  };
  setTimeout(()=>pick(1));
  return '<p>Click a word to see where it looks. Darker means more attention.</p><div id="heat"></div>';
}
async function compare(text){
  const parts=[['Bag of words',bagOfWords,text],['TF-IDF',tfidf,text],['Word2Vec',word2vec,text],
    ['Encoder fills the last word',encoder,text.replace(/\S+?([.!?]*)$/,'[MASK]$1')],['Decoder continues',decoder,text.replace(/[.!?]+$/,'')]];
  let html='';
  for(const [name,fn,input] of parts){
    let out; try{out=await fn(input);}catch(e){out=esc(e.message);}
    html+=`<section class="card"><h4>${name}</h4><div class="scroll">${out}</div></section>`;
  }
  return html;
}
Object.assign(pages,{
 tokens:['Tokenizer',tokens,'Splits text into the pieces a model reads.','Transformers are unbelievably useful.','Models see IDs, not letters.'],
 attention:['Attention heatmap',attention,'Real DistilBERT attention weights (last layer, heads averaged).','The cat sat on the mat because it was tired.','Attention weights are not a full explanation of a model.'],
 compare:['Compare',compare,'One sentence through several methods.','The farmer grows coffee on the hill.','Small models on tiny input, for illustration.']
});
Object.assign(diagrams,{
 tokens:flow('Tokenizer',[['Text'],['Split into word pieces'],['Look up IDs']],'This comes before any Transformer.'),
 attention:flow('Self-attention',[['Token vectors'],['Query','Key','Value'],['Query × Key → softmax'],['Weighted sum of Values']],'Each row of weights adds up to 100%.'),
 compare:''
});
let timer;
$('play').onclick=()=>{
  clearInterval(timer);
  const boxes=[...document.querySelectorAll('#arch rect')];let i=0;
  timer=setInterval(()=>{
    boxes.forEach((b,j)=>b.setAttribute('fill',j===i?'#fb8c1e':'#ffedd5'));
    if(i++>=boxes.length) clearInterval(timer);
  },700);
};
$('temp').oninput=()=>$('tv').textContent=$('temp').value;
$('temp').onchange=()=>$('run').onclick();
const base=show;
show=function(){
  clearInterval(timer);base();
  $('tempbox').hidden=current!=='decoder';
  $('play').hidden=current==='compare';
};
onhashchange=show;show();
