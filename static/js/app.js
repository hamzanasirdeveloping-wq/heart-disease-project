const form=document.getElementById("prediction-form");
const button=document.getElementById("submit-btn");
const placeholder=document.getElementById("placeholder");
const result=document.getElementById("result");
const errorBox=document.getElementById("error");
form.addEventListener("submit",async e=>{
 e.preventDefault(); errorBox.classList.add("hidden"); result.classList.add("hidden");
 placeholder.classList.remove("hidden"); button.disabled=true; button.textContent="Processing...";
 const payload={}; for(const [k,v] of new FormData(form).entries()) payload[k]=Number(v);
 try{
  const response=await fetch("/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
  const data=await response.json(); if(!response.ok) throw new Error(data.error||"Request failed");
  placeholder.classList.add("hidden"); result.classList.remove("hidden");
  document.getElementById("result-title").textContent="Dataset class "+data.predicted_class;
  document.getElementById("description").textContent=data.meaning;
  document.getElementById("result-symbol").textContent=data.predicted_class;
  if(data.model_probability){
   const a=data.model_probability[0]*100,b=data.model_probability[1]*100;
   document.getElementById("p0").textContent=a.toFixed(1)+"%";
   document.getElementById("p1").textContent=b.toFixed(1)+"%";
   document.getElementById("bar0").style.width=a+"%";
   document.getElementById("bar1").style.width=b+"%";
  }
 }catch(err){placeholder.classList.add("hidden");errorBox.textContent=err.message;errorBox.classList.remove("hidden")}
 finally{button.disabled=false;button.textContent="Run educational classification →"}
});
