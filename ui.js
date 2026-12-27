const EX={
 bow:['I love coffee. I love tea','the cat sat. the dog sat on the mat','dog bites man. man bites dog'],
 tfidf:['coffee is hot. tea is hot. coffee is bitter','the sun is bright. the moon is bright','apple apple banana. banana mango'],
 w2v:['king rules the land. queen rules the land','dog chases the ball. cat chases the ball','i drink hot coffee. i drink hot tea'],
 encoder:['The farmer grows [MASK] on the hill.','Paris is the [MASK] of France.','He sat by the river [MASK].'],
 decoder:['The weather today is','Once upon a time','Two plus two equals'],
 encdec:['The book is on the table.','I love my family.','The bank of the river is green.'],
 tokens:['I am playing.','Transformers are unbelievably useful.','TokenizationIsFun 2026!'],
 attention:['The cat sat on the mat.','The dog did not cross the road because it was tired.','She went to the bank to deposit money.'],
 compare:['The farmer grows coffee on the hill.','I love reading good books.','The sun rises in the east.']
};
// Python equivalents of each method, with comments
const PY={
bow:`docs = [s.lower().split() for s in sentences]   # split into words
vocab = sorted({w for d in docs for w in d})     # unique words
counts = [[d.count(w) for w in vocab] for d in docs]  # count each word`,
tfidf:`import math
tf = d.count(w) / len(d)                 # how often in this sentence
df = sum(w in doc for doc in docs)       # sentences containing the word
idf = math.log((1 + len(docs)) / (1 + df)) + 1   # rarity
weight = tf * idf`,
w2v:`from gensim.models import Word2Vec
# sg=1 is skip-gram: predict neighbours from the centre word
model = Word2Vec(docs, vector_size=2, window=2, min_count=1, sg=1, epochs=300)
vector = model.wv["coffee"]`,
encoder:`from transformers import pipeline
fill = pipeline("fill-mask", model="distilbert-base-uncased")  # encoder
print(fill("Paris is the [MASK] of France."))  # top guesses for the blank`,
decoder:`from transformers import pipeline
write = pipeline("text-generation", model="distilgpt2")  # decoder
print(write("Once upon a time", max_new_tokens=20))      # continue the text`,
encdec:`from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
tok = AutoTokenizer.from_pretrained("t5-small")
model = AutoModelForSeq2SeqLM.from_pretrained("t5-small")
x = tok("translate English to French: I love tea.", return_tensors="pt")  # encode
y = model.generate(**x, max_new_tokens=40)                                # decode
print(tok.decode(y[0], skip_special_tokens=True))`,
tokens:`from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
ids = tok.encode("I am playing.")          # text to numbers
print(tok.convert_ids_to_tokens(ids))      # numbers to word pieces`,
attention:`scores = Q @ K.T / K.shape[-1] ** 0.5       # compare queries with keys
scores = scores.masked_fill(mask == 0, -1e9)  # masked attention only
weights = scores.softmax(dim=-1)             # each row adds to 1
output = weights @ V                         # mix the values`,
compare:`# Runs the methods above on the same sentence, one after another`
};
async function heatmap(text){
  const body=JSON.stringify({text,type:$('atype').value,head:$('head').value}); // send choices to Python
  const r=await fetch('attention',{method:'POST',body}).catch(()=>null);
  if(!r) return 'Start the site with <code>python server.py</code>.';
  const d=await r.json();
  if(d.error) return esc(d.error);
  // one row per word that is looking, one column per word being looked at
  return '<p>Rows look at columns. Darker means more attention.</p><table><tr><th></th>'+d.cols.map(c=>`<th>${esc(c)}</th>`).join('')+'</tr>'+
    d.attention.map((row,i)=>`<tr><th>${esc(d.rows[i])}</th>`+row.map(v=>`<td style="background:rgba(251,140,30,${v/Math.max(...row)})">${(v*100).toFixed(0)}</td>`).join('')+'</tr>').join('')+'</table>';
}
pages.attention=['Attention heatmap',heatmap,'Real weights from the last layer. Choose the attention type and head.',EX.attention[0],'Attention weights are not a full explanation of a model.'];
$('head').innerHTML='<option value="0">Average of heads</option>'+Array.from({length:12},(_,i)=>`<option value="${i+1}">Head ${i+1}</option>`).join('');
$('atype').onchange=$('head').onchange=()=>$('run').onclick();
const older=show;
show=function(){
  older();
  $('attnbox').hidden=current!=='attention';
  $('py').textContent=PY[current];
  $('examples').innerHTML='';
  EX[current].forEach((t,i)=>{
    const b=document.createElement('button');
    b.className='alt';b.textContent='Example '+(i+1);b.title=t;
    b.onclick=()=>{$('in').value=t;$('run').onclick();};
    $('examples').append(b,' ');
  });
};
onhashchange=show;show();
