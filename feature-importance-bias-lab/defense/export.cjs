const {chromium}=require('playwright');
const {pathToFileURL}=require('node:url');
(async()=>{
 const browser=await chromium.launch({channel:'msedge',headless:true});
 try {
 const p=await browser.newPage({viewport:{width:1280,height:720}});
 await p.goto(pathToFileURL(__dirname+'/index.html').href);
 await p.evaluate(()=>{
 const pages=[];
 for(let i=0;i<17;i++){
 show(i);
 const node=document.querySelector('main').cloneNode(true);
 node.querySelector('select').remove();
 node.querySelector('header').insertAdjacentHTML('beforeend','<span style="margin-left:auto">Feature Importance Bias Lab</span>');
 node.querySelector('footer').innerHTML='Кардиологические данные UCI Cleveland <b style="margin-left:auto">'+(i+1)+' / 17</b>';
 if(i===8)node.querySelector('small').textContent='PI возраста среди 13 исходных признаков. В таблице приведены средние места по пяти повторам. Выделен сценарий E06.';
 if(i===10)node.querySelector('.controls').textContent='Сравнение по пяти повторам на фиксированном разбиении';
 if(i===14)node.querySelector('#feedback').textContent='Ответ по данным эксперимента — возраст опустился с 6,4 до 8-го места.';
 pages.push(node);
 }
 document.body.replaceChildren(...pages);
 });
 await p.addStyleTag({content:'@page{size:1280px 720px;margin:0}main{height:720px;min-height:0;break-after:page}main:last-child{break-after:auto}body{print-color-adjust:exact}progress{display:none}'});
 const heights=await p.locator('main').evaluateAll(nodes=>nodes.map(n=>n.scrollHeight));
 if(heights.some(h=>h>720))throw Error(heights);
 await p.pdf({path:'../УНЦ_1_Защита.pdf',preferCSSPageSize:true,printBackground:true});
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
