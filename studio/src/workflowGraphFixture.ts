/** `count` instances, at the root, of one definition. */
export const instancesOf = (count: number, definition: Record<string, unknown>) => ({
  id: 'root',
  links: [],
  nodes: Array.from({ length: count }, (_value, id) => ({ id, type: definition.id })),
  definitions: { subgraphs: [definition] },
});
