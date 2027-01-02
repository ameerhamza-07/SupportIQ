// Run explicitly with node --test portfolio-demo/check.mjs after building.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { resolve, extname } from 'node:path';
import { chromium } from 'playwright-core';
const dist = new URL('./dist/', import.meta.url);
test('portfolio workflows at project subpath, desktop and mobile, no API access', async () => {
  const server = createServer(async (req,res)=>{
    try {
      const path=new URL(req.url,'http://localhost').pathname;
      const rel=path==='/SupportIQ/'?'index.html':path.replace(/^\/SupportIQ\//,'');
      if(!/^(index\.html|assets\/[A-Za-z0-9_.-]+)$/.test(rel)) return res.writeHead(404).end();
      const data=await readFile(new URL(rel,dist));
      res.writeHead(200,{'Content-Type':{'.html':'text/html','.js':'text/javascript','.css':'text/css'}[extname(rel)]||'application/octet-stream'}).end(data);
    }catch{res.writeHead(404).end();}
  });
  await new Promise((ok,fail)=>{server.once('error',fail);server.listen(0,'127.0.0.1',ok)});
  let browser;
  const origin='http://127.0.0.1:'+server.address().port;
  try {
    browser=await chromium.launch({headless:true,...(process.env.SUPPORTIQ_TEST_BROWSER?{executablePath:process.env.SUPPORTIQ_TEST_BROWSER}:{channel:'msedge'})});
    for(const width of [1280,390]){
      const context=await browser.newContext({viewport:{width,height:850},serviceWorkers:'block'});
      const page=await context.newPage();
      const failures=[];
      page.on('pageerror',e=>failures.push(e.message));
      await context.route('**/*',route=>{
        const u=new URL(route.request().url());
        if(u.origin!==origin || route.request().method()!=='GET' || !/^\/SupportIQ\/(?:assets\/[A-Za-z0-9_.-]+)?$/.test(u.pathname)){
          failures.push('Unexpected network request');return route.abort();
        }
        return route.continue();
      });
      await page.goto(origin+'/SupportIQ/');
      await page.getByRole('heading',{name:'Ticket workspace'}).waitFor();
      assert.equal(await page.getByRole('button',{name:'Approve example draft'}).count(),0);
      await page.getByRole('button',{name:'Show illustrative analysis'}).click();
      await page.getByRole('button',{name:'Approve example draft'}).click();
      await page.getByText('Approved locally.',{exact:false}).waitFor();
      await page.getByRole('button',{name:/Unverified warranty exception/}).click();
      await page.getByRole('button',{name:'Show illustrative analysis'}).click();
      assert.equal(await page.getByRole('button',{name:'Approve example draft'}).count(),0);
      await page.getByText('No supporting warranty exception',{exact:false}).waitFor();
      await page.getByRole('button',{name:/Unsafe instruction request/}).click();
      await page.getByRole('button',{name:'Show illustrative analysis'}).click();
      await page.getByText('Illustrative guardrail blocks',{exact:false}).waitFor();
      assert.equal(await page.getByRole('button',{name:'Approve example draft'}).count(),0);
      await page.getByRole('button',{name:'Evaluation',exact:true}).click();
      await page.getByRole('heading',{name:'Evaluation evidence'}).waitFor();
      await page.getByRole('button',{name:'Architecture',exact:true}).click();
      await page.getByRole('heading',{name:'Two deployment modes'}).waitFor();
      await page.getByRole('button',{name:'Reset demo'}).click();
      await page.getByRole('button',{name:'Show illustrative analysis'}).click();
      await page.getByRole('button',{name:'Reject draft'}).click();
      await page.getByText('Rejected locally.',{exact:false}).waitFor();
      await page.reload();
      await page.getByRole('button',{name:'Show illustrative analysis'}).waitFor();
      assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth),true);
      assert.deepEqual(failures,[]);
      await context.close();
    }
  }finally{await browser?.close();await new Promise(ok=>server.close(ok));}
});
