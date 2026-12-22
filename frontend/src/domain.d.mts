import type {Schema,Task,Values,Patient,Prediction} from './types';
export function csvRows(text:string):string[][];
export function parseBatch(text:string,schema:Schema,task:Task):{task:Task;features:Values}[];
export function csvTemplate(example:Values):string;
export function latestRisk(p:Patient):Prediction|null;
export function queueOf(patients:Patient[]):{patient:Patient;risk:Prediction}[];
