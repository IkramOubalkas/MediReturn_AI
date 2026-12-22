import {test} from 'node:test'; import assert from 'node:assert/strict'; import {parseBatch,csvTemplate,queueOf,csvRows} from '../src/domain.mjs';
const schema={n:{type:'integer',minimum:0,maximum:9,nullable:false},cat:{type:'string',values:['a,b','"q"'],nullable:true}};
test('template round trip',()=>assert.deepEqual(parseBatch(csvTemplate({n:2,cat:'a,b'}),schema,'regression'),[{task:'regression',features:{n:2,cat:'a,b'}}]));
test('nullable',()=>assert.equal(parseBatch('n,cat\r\n2,',schema,'classification')[0].features.cat,null));
test('reject fractional',()=>assert.throws(()=>parseBatch('n,cat\n2.5,',schema,'classification')));
test('reject extra field',()=>assert.throws(()=>parseBatch('n,cat,secret\n2,,x',schema,'classification')));
test('reject more than fifty',()=>assert.throws(()=>parseBatch('n,cat\n'+Array(51).fill('1,').join('\n'),schema,'classification')));
test('quotes',()=>assert.deepEqual(csvRows('"a,b","""q"""'),[['a,b','"q"']]));
test('latest risk only',()=>assert.equal(queueOf([{predictions:[{task:'classification',resultat:{revue_humaine:false}},{task:'classification',resultat:{revue_humaine:true}}]}]).length,0));
