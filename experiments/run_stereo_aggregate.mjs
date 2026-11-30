import {readFileSync} from "node:fs";
import {aggregate} from "./aggregate_stereo_refinement.mjs";
const reports=process.argv.slice(2).map(p=>JSON.parse(readFileSync(p,"utf8")));
console.log(JSON.stringify(aggregate(reports),null,2));
