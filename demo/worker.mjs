import factory from './router.mjs';
import { solve, solveAll } from './routing.mjs';

self.onmessage = async ({data}) => {
  try {
    const progress=phase=>self.postMessage({phase});
    if (data.all || data.keys.length>1)
      self.postMessage({batch:await solveAll(data.model,factory,progress,data.all ? null : data.keys)});
    else self.postMessage({result:await solve(data.model,data.key,factory,progress)});
  } catch (e) {
    self.postMessage({error:String(e.message || e)});
  }
};
