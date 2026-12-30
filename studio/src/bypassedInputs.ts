/**
 * The inputs of a node as ComfyUI's page counts them, and the one a bypassed node hands on as an output. The rule is
 * the page's own (`bypassInputIndex`), as the companion's compiler applies it. The page counts every declared input,
 * widgets included, although a saved file leaves out a widget's socket while no wire feeds it.
 */
type Json = Record<string, any>;
export interface DrawnInput {
  type: unknown;
  link: unknown;
}

const MATCH = 'COMFY_MATCHTYPE_V3';
const AUTOGROW = 'COMFY_AUTOGROW_V3';
const ANY = '*';

/** The type the page gives a slot: the declared one, or the file's where the wires decide it or nothing declares one. */
export function slotType(spec: unknown, saved: unknown): unknown {
  const kind = Array.isArray(spec) ? spec[0] : spec;
  if (kind === undefined || kind === MATCH) return saved;
  return Array.isArray(kind) ? 'COMBO' : kind;
}

/** A node's inputs in the page's order: the declared ones, each with its dynamic children, then what only the file has. */
export function drawnInputs(sockets: Json[], declared: [string, unknown][]): DrawnInput[] {
  const drawn: DrawnInput[] = [];
  const draw = (socket: Json | undefined, spec?: unknown) =>
    drawn.push({ type: slotType(spec, socket?.type), link: socket?.link ?? null });
  if (!declared.length) {
    for (const socket of sockets) draw(socket);
    return drawn;
  }
  const named = new Map<string, Json[]>();
  const children = new Map<string, Json[]>();
  for (const socket of sockets) {
    const name = String(socket.name);
    const parent = name.split('.', 1)[0];
    if (parent !== name) children.set(parent, [...(children.get(parent) ?? []), socket]);
    else if (named.has(name)) named.get(name)!.push(socket);
    else named.set(name, [socket]);
  }
  for (const [name, spec] of declared) {
    // Sockets of one name belong to the inputs of that name in their order.
    if (!Array.isArray(spec) || spec[0] !== AUTOGROW) draw(named.get(name)?.shift(), spec);
    else named.delete(name);
    for (const child of children.get(name) ?? []) draw(child);
    children.delete(name);
  }
  for (const socket of [...named.values(), ...children.values()].flat()) draw(socket);
  return drawn;
}

/** The types a slot names, in small letters; '' stands for any. */
const parts = (type: unknown) =>
  String(type || '')
    .toLowerCase()
    .split(',')
    .map((part) => (part === ANY ? '' : part));

const connects = (one: string[], other: string[]) =>
  one.includes('') || other.includes('') || one.some((part) => other.includes(part));

/** A bypassed node's inputs, indexed once however many slots read through it. */
export class BypassedInputs {
  private readonly first = new Map<unknown, number>();
  private readonly holding = new Map<string, number[]>();
  private readonly inputs: DrawnInput[];
  private readonly types: string[][];

  constructor(inputs: DrawnInput[]) {
    this.inputs = inputs;
    this.types = inputs.map((input) => parts(input.type));
    inputs.forEach((input, index) => {
      if (!this.first.has(input.type)) this.first.set(input.type, index);
      for (const part of new Set(this.types[index]))
        if (this.holding.has(part)) this.holding.get(part)!.push(index);
        else this.holding.set(part, [index]);
    });
  }

  /**
   * The input handed on as output `slot` of type `output` to an input of type `wanted`, or nothing. Whether a wire
   * feeds that input plays no part.
   */
  handedOn(output: unknown, slot: number, wanted: unknown): DrawnInput | undefined {
    if (wanted === ANY || wanted === '') return this.inputs[slot] ?? this.inputs[0];
    const given = parts(output);
    const asked = parts(wanted);
    const fits = (index: number) =>
      connects(this.types[index], given) && connects(this.types[index], asked);
    if (slot < this.inputs.length && fits(slot)) return this.inputs[slot];
    const same = this.first.get(wanted);
    if (same !== undefined) return this.inputs[same];
    const candidates = asked.includes('')
      ? this.inputs.map((_, index) => index)
      : ['', ...asked].flatMap((part) => this.holding.get(part) ?? []);
    const found = candidates.filter(fits);
    return found.length ? this.inputs[found.reduce((a, b) => Math.min(a, b))] : undefined;
  }
}
