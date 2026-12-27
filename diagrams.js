// Each row is one layer; boxes in a row sit side by side.
const flow=(title,rows,note)=>{
  const h=rows.length*64;
  let s=`<h4>${title}</h4><svg viewBox="0 0 600 ${h}" role="img" aria-label="${title}: ${rows.flat().join(', ')}">`;
  rows.forEach((row,r)=>{
    const w=600/row.length;
    row.forEach((t,i)=>{
      const x=i*w+8, y=r*64+4;
      s+=`<rect x="${x}" y="${y}" width="${w-16}" height="40" rx="8" fill="#ffedd5" stroke="#c2410c"/><text x="${x+(w-16)/2}" y="${y+25}" text-anchor="middle" font-size="13">${t}</text>`;
    });
    if(r<rows.length-1) s+=`<text x="300" y="${r*64+60}" text-anchor="middle" font-size="18" fill="#c2410c">↓</text>`;
  });
  return s+`</svg><p>${note}</p>`;
};
const diagrams={
 bow:flow('Bag of words',[['Sentences'],['Tokenize'],['Build vocabulary'],['Count vector']],'No neural network.'),
 tfidf:flow('TF-IDF',[['Sentences'],['Term frequency','Inverse document frequency'],['Multiply'],['Weighted vector']],'No neural network.'),
 w2v:flow('Word2Vec (skip-gram)',[['Centre word'],['Embedding lookup'],['Score against context vectors'],['Real neighbour or random word?']],'After training, the embeddings are the word vectors.'),
 encoder:flow('Transformer encoder (DistilBERT)',[['Tokens'],['Word + position embeddings'],['Self-attention (sees all words)'],['Add and normalise'],['Feed-forward'],['Add and normalise'],['[MASK] prediction']],'The attention and feed-forward block repeats 6 times.'),
 decoder:flow('Transformer decoder (DistilGPT-2)',[['Tokens'],['Word + position embeddings'],['Masked self-attention (earlier words only)'],['Add and normalise'],['Feed-forward'],['Add and normalise'],['Next-token probabilities']],'The attention and feed-forward block repeats 6 times. Layer order is simplified.'),
 encdec:flow('Transformer encoder-decoder (T5)',[['English tokens','French tokens so far'],['Encoder: self-attention','Decoder: masked self-attention'],['Encoder: feed-forward','Cross-attention (reads encoder output)'],['Encoder output → cross-attention','Decoder: feed-forward'],['','Next French token']],'Left column is the encoder, right column is the decoder.')
  +flow('Earlier: RNN / LSTM',[['Word 1','Word 2','Word 3'],['State 1 →','State 2 →','Final state']],'Words are processed one after another.')
  +flow('Earlier: seq2seq with attention',[['RNN encoder states'],['Attention: weight each state'],['Context vector'],['RNN decoder'],['Output word']],'The decoder looks back at every input word.')
};
