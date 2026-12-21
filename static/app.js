const $=id=>document.getElementById(id), leaf=$('leaf'),submit=$('submit'),preview=$('preview');let objectURL;
leaf.addEventListener('change',()=>{if(objectURL)URL.revokeObjectURL(objectURL);const f=leaf.files[0];submit.disabled=!f;preview.hidden=!f;$('error').hidden=true;if(f){objectURL=URL.createObjectURL(f);preview.src=objectURL;}});
$('form').addEventListener('submit',async e=>{e.preventDefault();submit.disabled=true;submit.textContent='Analyzing…';$('error').hidden=true;$('results').hidden=true;$('empty').hidden=false;$('maps').hidden=true;
try{const res=await fetch('/analyze',{method:'POST',body:new FormData(e.target)});const data=await res.json();if(!res.ok)throw Error(data.error||'Prediction not available');
$('empty').hidden=true;$('results').hidden=false;$('maps').hidden=false;
$('status').textContent=data.uncertain?'Uncertain match · retake or confirm':'High model score · confirm before treatment';$('status').className='status'+(data.uncertain?' warn':'');
$('crop').textContent=data.crop;$('disease').textContent=data.disease;$('prob').textContent=(data.confidence*100).toFixed(1)+'%';$('fill').style.width=(data.confidence*100)+'%';$('top').replaceChildren();
for(const p of data.top){const row=document.createElement('div');row.className='candidate';const a=document.createElement('span'),b=document.createElement('b');a.textContent=p.crop+' · '+p.disease;b.textContent=(p.confidence*100).toFixed(1)+'%';row.append(a,b);$('top').append(row);}
$('advice').textContent=data.recommendation;$('latency').textContent='Server processing: '+data.seconds+' s';$('view').src=data.view;$('heatmap').src=data.heatmap;
}catch(err){$('error').textContent=err.message;$('error').hidden=false;}finally{submit.textContent='Analyze leaf →';submit.disabled=!leaf.files.length;}});
