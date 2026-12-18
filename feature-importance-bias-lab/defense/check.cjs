const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
(async()=>{
 const browser=await chromium.launch({channel:'msedge',headless:true});
 try {
 const p=await browser.newPage();
 const errors=[];
 p.on('pageerror', e=>errors.push(String(e)));
 await p.goto(pathToFileURL(__dirname+'/index.html').href);
 await p.locator('#jump option').first().waitFor({state:'attached',timeout:3000});
 for(const [width,height] of [[1280,720],[1024,768],[390,844]]){
 await p.setViewportSize({width,height});
 for(let i=0;i<17;i++){
 await p.selectOption('#jump',String(i));
 assert.ok((await p.innerText('#view')).length>60);
 if(i===8){
 for(const m of ['mdi','mdi_oob','pi'])await p.click('[data-key="'+m+'"]');
 await p.click('[data-cell="E05"]');
 assert.match(await p.innerText('#detail'),/0,627/);
 }
 if(i===10){await p.click('[data-key="fold"]');assert.match(await p.innerText('#view'),/0,25/);await p.click('[data-key="model_seed"]')}
 if(i===14){await p.click('[data-answer="down"]');assert.match(await p.innerText('#feedback'),/Верно/)}
 const size=await p.evaluate(()=>[document.documentElement.scrollWidth,document.documentElement.scrollHeight]);
 if(size[0]>width||width>=1000&&size[1]>height+1)errors.push([width,i+1,size]);
 }
 }
 await p.click('#speak');assert.ok(await p.isVisible('#notes'));
 await p.keyboard.press('ArrowLeft');assert.equal(await p.inputValue('#jump'),'15');
 assert.deepEqual(errors,[]);
 console.log('Verified 17 views at 3 sizes and interactive controls.');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
