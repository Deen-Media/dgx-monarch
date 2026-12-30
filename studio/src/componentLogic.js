// Test support: run a component's own script, and the expressions its markup uses, on Svelte's
// client runtime without a DOM. State, deriveds and effects behave as they do in the browser.
import { readFile } from 'node:fs/promises';
import ts from 'typescript';
import { compileModule, parse } from 'svelte/compiler';
import './renderHarness.js';

const client = new URL('../node_modules/svelte/src/index-client.js', import.meta.url).href;
/** @param {string} source */
const moduleURL = (source) =>
  `data:text/javascript;base64,${Buffer.from(source).toString('base64')}`;
const effects = new URL(
  '../node_modules/svelte/src/internal/client/reactivity/effects.js',
  import.meta.url,
).href;
// Lifecycle calls need a mounted component; here a mount runs at once, and `stop` leaves the
// component: it runs what a mount returned and what onDestroy was given.
const lifecycle = moduleURL(
  `export * from ${JSON.stringify(client)};
import { teardown } from ${JSON.stringify(effects)};
export const onDestroy = (run) => void teardown(run);
export const onMount = (run) => {
  const stop = run();
  if (typeof stop === 'function') teardown(stop);
};`,
);
/** @type {{ flushSync: (run?: () => void) => void }} */
const { flushSync } = await import(client);
export { flushSync };

/** @param {string} path */
const read = (path) => readFile(new URL(path, import.meta.url), 'utf8');

/**
 * The source of an attribute's expression, or of a `bind:` target, on the first `tag` element
 * whose own source holds `mark`; '' when that element has no such attribute.
 * @param {string} path
 * @param {string} tag
 * @param {string} mark
 * @param {string} attribute
 * @returns {Promise<string>}
 */
export async function markupExpression(path, tag, mark, attribute) {
  const source = await read(path);
  /** @type {any[]} */
  const queue = [parse(source, { modern: true }).fragment];
  for (const node of queue) {
    if (node.type === 'RegularElement' && node.name === tag) {
      const end = node.fragment.nodes[0]?.start ?? node.end;
      if (source.slice(node.start, end).includes(mark)) {
        const found = node.attributes.find(
          (/** @type {any} */ item) =>
            (item.type === 'BindDirective' ? `bind:${item.name}` : item.name) === attribute,
        );
        const value = found && (found.expression ?? found.value.expression);
        return value ? source.slice(value.start, value.end) : '';
      }
    }
    for (const value of Object.values(node))
      for (const child of Array.isArray(value) ? value : [value])
        if (child && typeof child.type === 'string') queue.push(child);
  }
  throw new Error(`${path} has no ${tag} element with ${mark}`);
}

/**
 * Run the component's script in an effect root. `expose` names expressions, evaluated in the
 * script's scope at each call; `set` replaces props as a parent's new render would.
 * @param {string} path
 * @param {Record<string, unknown>} props
 * @param {Record<string, string>} expose
 * @returns {Promise<Record<string, (...args: any[]) => any>>}
 */
export async function componentLogic(path, props, expose) {
  const component = await read(path);
  const script = component.slice(component.indexOf('>') + 1, component.indexOf('</script>'));
  const ast = ts.createSourceFile('component.ts', script, ts.ScriptTarget.Latest, true);
  /** @type {string[]} */
  const imports = [],
    /** @type {string[]} */
    body = [],
    /** @type {string[]} */
    names = [];
  for (const statement of ast.statements) {
    const text = statement.getText(ast);
    if (ts.isImportDeclaration(statement)) {
      // A child component is markup, which this harness does not render.
      if (/from '[^']*\/components\/[^']*\.svelte'|from '\.\/[A-Z]\w*\.svelte'/.test(text))
        continue;
      imports.push(
        text.replace(/from '([^']+)'/, (_match, /** @type {string} */ specifier) => {
          if (specifier === 'svelte') return `from ${JSON.stringify(lifecycle)}`;
          if (!specifier.startsWith('.')) return `from '${specifier}'`;
          return `from ${JSON.stringify(new URL(`${specifier}.ts`, new URL(path, import.meta.url)).href)}`;
        }),
      );
    } else if (text.includes('$props()') && ts.isVariableStatement(statement)) {
      const [declaration] = statement.declarationList.declarations;
      if (!ts.isObjectBindingPattern(declaration.name)) throw new Error(`${path}: props pattern`);
      for (const element of declaration.name.elements) {
        const name = element.name.getText(ast),
          initial = element.initializer?.getText(ast).replace(/^\$bindable\((.*)\)$/s, '$1');
        names.push(name);
        body.push(`let ${name} = $state.raw(props.${name} ?? (${initial || 'undefined'}));`);
      }
    } else body.push(text);
  }
  const source = `${imports.join('\n')}
export function run(props) {
  let api;
  const stop = $effect.root(() => {
    ${body.join('\n')}
    api = {
      set: (next) => {
        ${names.map((name) => `if ('${name}' in next) ${name} = next.${name};`).join('\n')}
      },
      ${Object.entries(expose)
        .map(([name, expression]) => `${name}: (...args) => (${expression}),`)
        .join('\n')}
    };
  });
  return { ...api, stop };
}`;
  const plain = ts.transpile(source, {
    target: ts.ScriptTarget.ESNext,
    module: ts.ModuleKind.ESNext,
  });
  const compiled = compileModule(plain, { filename: 'logic.svelte.js', generate: 'client' }).js
    .code;
  const resolved = compiled.replace(
    /from ['"](svelte\/[^'"]+)['"]/g,
    (_match, specifier) => `from ${JSON.stringify(import.meta.resolve(specifier))}`,
  );
  const { run } = await import(moduleURL(resolved));
  const view = run(props);
  flushSync();
  return view;
}
